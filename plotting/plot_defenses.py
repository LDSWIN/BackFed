#!/usr/bin/env python3
"""
Reusable plotting tool for comparing server-side defenses under the same attack in BackFed.

Features:
  - Recursively discovers BackFed Hydra output runs (supports single runs, multirun sweeps,
    and merging multiple output folders).
  - Reads exact experiment metadata from `.hydra/config.yaml` (fallback to folder name).
  - Automatically handles repeated/interrupted runs (keeps the run with the most rounds,
    and skips runs shorter than `--min-rounds`).
  - Generates publication-ready line charts:
      1. Per-attack 2-panel Clean ACC & Backdoor ASR vs. Round (`<attack>_acc_asr.<ext>`)
      2. Per-attack 2-panel Detection TPR & FPR vs. Round (`<attack>_detection.<ext>`)
      3. Multi-attack overview grid (`overview_acc_asr.<ext>`)
  - Exports summary metric tables (`summary_metrics.csv` and `summary_metrics.md`).

Example usage:
  python plotting/plot_defenses.py \
      --input outputs/cifar10_resnet18_iid_data_poison

  python plotting/plot_defenses.py \
      --input outputs/cifar10_resnet18_iid_data_poison outputs/cifar10_resnet18_iid_model_poison \
      --output-dir plotting/figures/cifar10_iid_all \
      --smooth 3 --format png pdf
"""

import argparse
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


# Display names and consistent visual styling for BackFed server-side defenses
DEFENSE_DISPLAY_NAMES: Dict[str, str] = {
    "unweighted_fedavg": "FedAvg",
    "weighted_fedavg": "WeightedFedAvg",
    "mars": "MARS",
    "flame": "FLAME",
    "deepsight": "DeepSight",
    "rflbat": "RFLBAT",
    "alignins": "AlignIns",
    "indicator": "Indicator",
    "fldetector": "FLDetector",
    "multi_metrics": "MultiMetrics",
    "feddlad": "FedDLAD",
    "snowball": "Snowball",
    "ad_multi_krum": "AD-MultiKrum",
    "coordinate_median": "CoordMedian",
    "geometric_median": "GeoMedian",
    "foolsgold": "FoolsGold",
    "norm_clipping": "NormClip",
    "weakdp": "WeakDP",
    "crfl": "CRFL",
    "trimmed_mean": "TrimmedMean",
    "multi_krum": "MultiKrum",
    "krum": "Krum",
    "bulyan": "Bulyan",
    "robustlr": "RobustLR",
    "fltrust": "FLTrust",
    "flare": "FLARE",
}

DEFENSE_DEFAULT_ORDER: List[str] = [
    "unweighted_fedavg",
    "mars",
    "flame",
    "deepsight",
    "rflbat",
    "alignins",
    "coordinate_median",
    "geometric_median",
    "foolsgold",
    "norm_clipping",
    "weakdp",
    "indicator",
    "fldetector",
]

ATTACK_DISPLAY_NAMES: Dict[str, str] = {
    "badnets": "BadNets",
    "pattern": "Pattern",
    "pixel": "Pixel",
    "blended": "Blended",
    "iba": "IBA",
    "distributed": "DBA (Distributed)",
    "centralized": "Centralized",
    "a3fl": "A3FL",
    "edge_case": "Edge-Case",
    "cerberus": "CerP (Cerberus)",
    "chameleon": "Chameleon",
    "anticipate": "Anticipate",
    "neurotoxin": "Neurotoxin",
    "3dfed": "3DFed",
}

# Fixed color / linestyle / marker palette for visual consistency across all figures
DEFENSE_STYLES: Dict[str, Dict] = {
    "unweighted_fedavg": {"color": "#4D4D4D", "linestyle": "--", "marker": "o", "linewidth": 1.8, "zorder": 3},
    "mars":              {"color": "#D62728", "linestyle": "-",  "marker": "*", "linewidth": 2.6, "zorder": 10},
    "flame":             {"color": "#1F77B4", "linestyle": "-",  "marker": "s", "linewidth": 1.9, "zorder": 6},
    "deepsight":         {"color": "#2CA02C", "linestyle": "-",  "marker": "^", "linewidth": 1.9, "zorder": 6},
    "rflbat":            {"color": "#FF7F0E", "linestyle": "-.", "marker": "D", "linewidth": 1.8, "zorder": 5},
    "alignins":          {"color": "#9467BD", "linestyle": "-",  "marker": "v", "linewidth": 1.9, "zorder": 6},
    "coordinate_median": {"color": "#8C564B", "linestyle": ":",  "marker": "P", "linewidth": 1.8, "zorder": 4},
    "geometric_median":  {"color": "#E377C2", "linestyle": "-.", "marker": "X", "linewidth": 1.8, "zorder": 4},
    "foolsgold":         {"color": "#BCBD22", "linestyle": "--", "marker": "<", "linewidth": 1.8, "zorder": 4},
    "norm_clipping":     {"color": "#17BECF", "linestyle": ":",  "marker": ">", "linewidth": 1.8, "zorder": 4},
    "weakdp":            {"color": "#393B79", "linestyle": "-.", "marker": "d", "linewidth": 1.8, "zorder": 4},
    "indicator":         {"color": "#637939", "linestyle": "-",  "marker": "h", "linewidth": 1.8, "zorder": 5},
    "fldetector":        {"color": "#AD494A", "linestyle": ":",  "marker": "p", "linewidth": 1.8, "zorder": 4},
}

FALLBACK_COLORS = plt.get_cmap("tab20").colors
FALLBACK_LINESTYLES = ["-", "--", "-.", ":"]
FALLBACK_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">"]


def setup_matplotlib_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.bbox": "tight",
    })


def get_defense_style(defense: str, fallback_idx: int) -> Dict:
    if defense in DEFENSE_STYLES:
        return DEFENSE_STYLES[defense]
    return {
        "color": FALLBACK_COLORS[fallback_idx % len(FALLBACK_COLORS)],
        "linestyle": FALLBACK_LINESTYLES[fallback_idx % len(FALLBACK_LINESTYLES)],
        "marker": FALLBACK_MARKERS[fallback_idx % len(FALLBACK_MARKERS)],
        "linewidth": 1.8,
        "zorder": 4,
    }


def format_attack_key(model_poison: str, data_poison: str, no_attack: bool = False) -> Tuple[str, str]:
    """Return (machine_key, pretty_title) for an attack configuration."""
    if no_attack:
        return "no_attack", "No Attack (Benign)"
    mp = (model_poison or "base").lower()
    dp = (data_poison or "unknown").lower()
    if mp == "base":
        return dp, ATTACK_DISPLAY_NAMES.get(dp, dp)
    if mp == dp:
        return mp, ATTACK_DISPLAY_NAMES.get(mp, mp)
    mp_pretty = ATTACK_DISPLAY_NAMES.get(mp, mp)
    dp_pretty = ATTACK_DISPLAY_NAMES.get(dp, dp)
    return f"{mp}_{dp}", f"{mp_pretty} ({dp_pretty})"


def format_scenario_label(meta: Dict) -> str:
    dataset = meta.get("dataset", "Dataset")
    model = meta.get("model", "Model")
    partitioner = str(meta.get("partitioner", "")).lower()
    alpha = meta.get("alpha", None)
    if partitioner == "uniform":
        dist = "IID"
    elif partitioner == "dirichlet" and alpha is not None:
        dist = f"Non-IID (alpha={alpha})"
    elif partitioner:
        dist = partitioner
    else:
        dist = ""
    return " | ".join(x for x in [dataset, model, dist] if x)


def parse_run_metadata(run_dir: Path) -> Optional[Dict]:
    """Extract metadata from `.hydra/config.yaml`, with directory-name fallback."""
    hydra_cfg = run_dir / ".hydra" / "config.yaml"
    if hydra_cfg.is_file():
        try:
            with open(hydra_cfg, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            no_attack = bool(cfg.get("no_attack", False))
            atk_cfg = cfg.get("atk_config") or {}
            return {
                "aggregator": str(cfg.get("aggregator", "unknown")).lower(),
                "model_poison_method": str(atk_cfg.get("model_poison_method", "base")).lower(),
                "data_poison_method": str(atk_cfg.get("data_poison_method", "unknown")).lower(),
                "no_attack": no_attack,
                "dataset": str(cfg.get("dataset", "")),
                "model": str(cfg.get("model", "")),
                "partitioner": str(cfg.get("partitioner", "")),
                "alpha": cfg.get("alpha", None),
                "poison_start_round": atk_cfg.get("poison_start_round", None),
                "poison_end_round": atk_cfg.get("poison_end_round", None),
            }
        except Exception as exc:
            print(f"[WARN] Failed to parse {hydra_cfg}: {exc}")

    # Fallback: parse folder name `<job_num>_<aggregator>_<model_poison>_<data_poison>`
    m = re.match(r"^\d+_(.+?)_(base|chameleon|neurotoxin|anticipate|cerberus|3dfed)_(.+)$", run_dir.name)
    if m:
        return {
            "aggregator": m.group(1).lower(),
            "model_poison_method": m.group(2).lower(),
            "data_poison_method": m.group(3).lower(),
            "no_attack": False,
            "dataset": "",
            "model": "",
            "partitioner": "",
            "alpha": None,
            "poison_start_round": None,
            "poison_end_round": None,
        }
    return None


def discover_runs(
    input_dirs: List[Path],
    min_rounds: int = 5,
    attack_filter: Optional[List[str]] = None,
    defense_filter: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Dict]]:
    """
    Scan input directories for BackFed CSV logs.

    Returns nested dict:
        runs[attack_key][defense_name] = {
            "df": pd.DataFrame,
            "meta": dict,
            "attack_title": str,
            "csv_path": Path,
        }
    If duplicate (attack_key, defense_name) entries exist, keeps the one with more rows
    (breaking ties by latest mtime).
    """
    attack_filter_set = {a.lower() for a in attack_filter} if attack_filter else None
    defense_filter_set = {d.lower() for d in defense_filter} if defense_filter else None

    csv_files: List[Path] = []
    for base in input_dirs:
        if not base.exists():
            print(f"[WARN] Input path does not exist: {base}")
            continue
        if base.is_file() and base.suffix == ".csv":
            csv_files.append(base)
        else:
            csv_files.extend(sorted(base.rglob("*.csv")))

    runs: Dict[str, Dict[str, Dict]] = {}
    skipped_short: List[Tuple[str, int]] = []

    for csv_path in csv_files:
        # Ignore our own exported summary tables if someone points to a parent folder
        if csv_path.name == "summary_metrics.csv":
            continue

        run_dir = csv_path.parent
        meta = parse_run_metadata(run_dir)
        if meta is None:
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            print(f"[WARN] Could not read CSV {csv_path}: {exc}")
            continue

        if "round" not in df.columns or len(df) < min_rounds:
            skipped_short.append((str(run_dir.name), len(df)))
            continue

        df = df.sort_values("round").drop_duplicates(subset=["round"], keep="last").reset_index(drop=True)

        defense = meta["aggregator"]
        attack_key, attack_title = format_attack_key(
            meta["model_poison_method"], meta["data_poison_method"], meta["no_attack"]
        )

        if defense_filter_set is not None and defense not in defense_filter_set:
            continue
        if attack_filter_set is not None:
            if (
                attack_key not in attack_filter_set
                and meta["data_poison_method"] not in attack_filter_set
                and meta["model_poison_method"] not in attack_filter_set
            ):
                continue

        existing = runs.get(attack_key, {}).get(defense)
        if existing is not None:
            prev_len = len(existing["df"])
            cur_len = len(df)
            if cur_len < prev_len:
                continue
            if cur_len == prev_len and csv_path.stat().st_mtime <= existing["csv_path"].stat().st_mtime:
                continue

        runs.setdefault(attack_key, {})[defense] = {
            "df": df,
            "meta": meta,
            "attack_title": attack_title,
            "csv_path": csv_path,
        }

    if skipped_short:
        print(f"[INFO] Skipped {len(skipped_short)} incomplete run(s) (< {min_rounds} rounds):")
        for name, n_rows in skipped_short:
            print(f"       - {name} ({n_rows} rounds)")

    return runs


def ordered_defenses(defenses: List[str], custom_order: Optional[List[str]] = None) -> List[str]:
    priority = [d.lower() for d in custom_order] if custom_order else DEFENSE_DEFAULT_ORDER
    rank = {d: i for i, d in enumerate(priority)}
    return sorted(defenses, key=lambda d: (rank.get(d, 999), d))


def smooth_series(values: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return values
    return values.rolling(window=window, min_periods=1).mean()


def plot_single_attack_acc_asr(
    attack_key: str,
    defense_map: Dict[str, Dict],
    output_dir: Path,
    formats: List[str],
    dpi: int,
    smooth: int,
    defense_order: Optional[List[str]],
) -> None:
    defenses = ordered_defenses(list(defense_map.keys()), defense_order)
    first_entry = defense_map[defenses[0]]
    attack_title = first_entry["attack_title"]
    scenario_label = format_scenario_label(first_entry["meta"])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=dpi)
    ax_acc, ax_asr = axes

    for idx, defense in enumerate(defenses):
        entry = defense_map[defense]
        df = entry["df"]
        style = get_defense_style(defense, idx)
        label = DEFENSE_DISPLAY_NAMES.get(defense, defense)

        rounds = df["round"]
        markevery = max(1, len(rounds) // 10)
        marker_size = 7.5 if defense == "mars" else 5.0

        if "test_clean_acc" in df.columns:
            y_acc_raw = df["test_clean_acc"] * 100.0
            y_acc = smooth_series(y_acc_raw, smooth)
            if smooth > 1:
                ax_acc.plot(rounds, y_acc_raw, color=style["color"], alpha=0.18, linewidth=1.0)
            ax_acc.plot(
                rounds,
                y_acc,
                label=label,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                marker=style["marker"],
                markersize=marker_size,
                markevery=markevery,
                zorder=style["zorder"],
            )

        if "test_backdoor_acc" in df.columns:
            y_asr_raw = df["test_backdoor_acc"] * 100.0
            y_asr = smooth_series(y_asr_raw, smooth)
            if smooth > 1:
                ax_asr.plot(rounds, y_asr_raw, color=style["color"], alpha=0.18, linewidth=1.0)
            ax_asr.plot(
                rounds,
                y_asr,
                label=label,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                marker=style["marker"],
                markersize=marker_size,
                markevery=markevery,
                zorder=style["zorder"],
            )

    # Mark poison end round if training continues after poisoning stops
    poison_end = first_entry["meta"].get("poison_end_round")
    max_round = max(int(e["df"]["round"].max()) for e in defense_map.values())
    min_round = min(int(e["df"]["round"].min()) for e in defense_map.values())
    if poison_end is not None and min_round <= int(poison_end) < max_round:
        for ax in axes:
            ax.axvline(int(poison_end), color="black", linestyle=":", linewidth=1.2, alpha=0.7)
            ax.text(
                int(poison_end), 0.98, " Attack stops",
                transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=9, color="#333333",
            )

    ax_acc.set_title("Main Task Accuracy (ACC ↑)")
    ax_acc.set_xlabel("Communication Round")
    ax_acc.set_ylabel("Clean Accuracy (%)")
    ax_acc.set_ylim(-2, 102)

    ax_asr.set_title("Backdoor Attack Success Rate (ASR ↓)")
    ax_asr.set_xlabel("Communication Round")
    ax_asr.set_ylabel("Attack Success Rate (%)")
    ax_asr.set_ylim(-2, 102)

    handles, labels = ax_acc.get_legend_handles_labels()
    ncol = min(len(labels), 6)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=ncol,
        frameon=True,
        framealpha=0.92,
        edgecolor="#CCCCCC",
    )

    title_suffix = f" ({scenario_label})" if scenario_label else ""
    fig.suptitle(f"Attack: {attack_title}{title_suffix}", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86 if len(labels) <= 6 else 0.80])

    for ext in formats:
        out_path = output_dir / f"{attack_key}_acc_asr.{ext}"
        fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_single_attack_detection(
    attack_key: str,
    defense_map: Dict[str, Dict],
    output_dir: Path,
    formats: List[str],
    dpi: int,
    det_window: int,
    defense_order: Optional[List[str]],
) -> None:
    """Plot rolling TPR & FPR curves for anomaly-detection defenses that log TPR/TNR."""
    ad_defenses = []
    for d in ordered_defenses(list(defense_map.keys()), defense_order):
        df = defense_map[d]["df"]
        if "TPR" in df.columns and df["TPR"].notna().any():
            ad_defenses.append(d)

    if not ad_defenses:
        return

    first_entry = defense_map[ad_defenses[0]]
    attack_title = first_entry["attack_title"]
    scenario_label = format_scenario_label(first_entry["meta"])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=dpi)
    ax_tpr, ax_fpr = axes

    for idx, defense in enumerate(ad_defenses):
        df = defense_map[defense]["df"]
        valid = df[df["TPR"].notna()].copy()
        style = get_defense_style(defense, idx)
        label = DEFENSE_DISPLAY_NAMES.get(defense, defense)

        rounds = valid["round"]
        markevery = max(1, len(rounds) // 10)
        marker_size = 7.5 if defense == "mars" else 5.0

        tpr_smooth = smooth_series(valid["TPR"] * 100.0, det_window)
        ax_tpr.plot(
            rounds,
            tpr_smooth,
            label=label,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            marker=style["marker"],
            markersize=marker_size,
            markevery=markevery,
            zorder=style["zorder"],
        )

        if "TNR" in valid.columns and valid["TNR"].notna().any():
            fpr_smooth = smooth_series((1.0 - valid["TNR"]) * 100.0, det_window)
            ax_fpr.plot(
                rounds,
                fpr_smooth,
                label=label,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                marker=style["marker"],
                markersize=marker_size,
                markevery=markevery,
                zorder=style["zorder"],
            )

    win_note = f" ({det_window}-round rolling avg)" if det_window > 1 else ""
    ax_tpr.set_title(f"True Positive Rate (TPR ↑){win_note}")
    ax_tpr.set_xlabel("Communication Round")
    ax_tpr.set_ylabel("TPR (%)")
    ax_tpr.set_ylim(-3, 105)

    ax_fpr.set_title(f"False Positive Rate (FPR ↓){win_note}")
    ax_fpr.set_xlabel("Communication Round")
    ax_fpr.set_ylabel("FPR = 1 - TNR (%)")
    ax_fpr.set_ylim(-3, 105)

    handles, labels = ax_tpr.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=min(len(labels), 6),
        frameon=True,
        framealpha=0.92,
        edgecolor="#CCCCCC",
    )

    title_suffix = f" ({scenario_label})" if scenario_label else ""
    fig.suptitle(f"Detection Performance — Attack: {attack_title}{title_suffix}", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])

    for ext in formats:
        out_path = output_dir / f"{attack_key}_detection.{ext}"
        fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_overview_grid(
    runs: Dict[str, Dict[str, Dict]],
    output_dir: Path,
    formats: List[str],
    dpi: int,
    smooth: int,
    defense_order: Optional[List[str]],
) -> None:
    """Create a 2 x N_attacks overview grid (Row 1: Clean ACC, Row 2: Backdoor ASR)."""
    attack_keys = sorted(runs.keys())
    if len(attack_keys) < 2:
        return

    all_defenses = ordered_defenses(
        sorted({d for dmap in runs.values() for d in dmap.keys()}), defense_order
    )
    n_cols = len(attack_keys)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.6 * n_cols, 7.6), dpi=dpi, squeeze=False)

    legend_handles = {}
    first_meta = next(iter(runs[attack_keys[0]].values()))["meta"]
    scenario_label = format_scenario_label(first_meta)

    for col, attack_key in enumerate(attack_keys):
        dmap = runs[attack_key]
        attack_title = next(iter(dmap.values()))["attack_title"]
        ax_acc = axes[0, col]
        ax_asr = axes[1, col]

        for idx, defense in enumerate(all_defenses):
            if defense not in dmap:
                continue
            df = dmap[defense]["df"]
            style = get_defense_style(defense, idx)
            label = DEFENSE_DISPLAY_NAMES.get(defense, defense)
            rounds = df["round"]
            markevery = max(1, len(rounds) // 8)
            marker_size = 6.5 if defense == "mars" else 4.2

            if "test_clean_acc" in df.columns:
                line, = ax_acc.plot(
                    rounds,
                    smooth_series(df["test_clean_acc"] * 100.0, smooth),
                    label=label,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=style["linewidth"],
                    marker=style["marker"],
                    markersize=marker_size,
                    markevery=markevery,
                    zorder=style["zorder"],
                )
                legend_handles[label] = line

            if "test_backdoor_acc" in df.columns:
                ax_asr.plot(
                    rounds,
                    smooth_series(df["test_backdoor_acc"] * 100.0, smooth),
                    label=label,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=style["linewidth"],
                    marker=style["marker"],
                    markersize=marker_size,
                    markevery=markevery,
                    zorder=style["zorder"],
                )

        ax_acc.set_title(attack_title)
        ax_acc.set_ylim(-2, 102)
        ax_asr.set_ylim(-2, 102)
        ax_asr.set_xlabel("Round")
        if col == 0:
            ax_acc.set_ylabel("Clean ACC (%) ↑")
            ax_asr.set_ylabel("Backdoor ASR (%) ↓")

    ordered_labels = [
        DEFENSE_DISPLAY_NAMES.get(d, d)
        for d in all_defenses
        if DEFENSE_DISPLAY_NAMES.get(d, d) in legend_handles
    ]
    handles = [legend_handles[lbl] for lbl in ordered_labels]
    ncol = min(len(ordered_labels), 6)
    fig.legend(
        handles,
        ordered_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=ncol,
        frameon=True,
        framealpha=0.92,
        edgecolor="#CCCCCC",
    )

    title_suffix = f" — {scenario_label}" if scenario_label else ""
    fig.suptitle(f"Server-Side Defense Comparison Across Attacks{title_suffix}", fontsize=14.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90 if len(ordered_labels) <= 6 else 0.86])

    for ext in formats:
        out_path = output_dir / f"overview_acc_asr.{ext}"
        fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def export_summary_tables(
    runs: Dict[str, Dict[str, Dict]],
    output_dir: Path,
    defense_order: Optional[List[str]],
    tail_rounds: int = 20,
) -> pd.DataFrame:
    rows = []
    for attack_key in sorted(runs.keys()):
        dmap = runs[attack_key]
        for defense in ordered_defenses(list(dmap.keys()), defense_order):
            entry = dmap[defense]
            df = entry["df"]
            tail = df.tail(min(tail_rounds, len(df)))

            final_acc = float(df["test_clean_acc"].iloc[-1] * 100.0) if "test_clean_acc" in df.columns else np.nan
            tail_acc = float(tail["test_clean_acc"].mean() * 100.0) if "test_clean_acc" in df.columns else np.nan
            final_asr = float(df["test_backdoor_acc"].iloc[-1] * 100.0) if "test_backdoor_acc" in df.columns else np.nan
            tail_asr = float(tail["test_backdoor_acc"].mean() * 100.0) if "test_backdoor_acc" in df.columns else np.nan

            has_tpr = "TPR" in df.columns and df["TPR"].notna().any()
            has_tnr = "TNR" in df.columns and df["TNR"].notna().any()
            has_dacc = "DACC" in df.columns and df["DACC"].notna().any()

            mean_tpr = float(df["TPR"].dropna().mean() * 100.0) if has_tpr else np.nan
            mean_fpr = float((1.0 - df["TNR"].dropna()).mean() * 100.0) if has_tnr else np.nan
            mean_dacc = float(df["DACC"].dropna().mean() * 100.0) if has_dacc else np.nan

            # CAD from MARS paper: (ACC + (1-ASR) + TPR + (1-FPR))/4 when TPR/FPR exist, else (ACC + (1-ASR))/2
            if not np.isnan(mean_tpr) and not np.isnan(mean_fpr):
                cad = (final_acc + (100.0 - final_asr) + mean_tpr + (100.0 - mean_fpr)) / 4.0
            else:
                cad = (final_acc + (100.0 - final_asr)) / 2.0

            rows.append({
                "Attack": entry["attack_title"],
                "Defense": DEFENSE_DISPLAY_NAMES.get(defense, defense),
                "Rounds": len(df),
                "Final ACC (%)": round(final_acc, 2),
                f"Last-{tail_rounds} ACC (%)": round(tail_acc, 2),
                "Final ASR (%)": round(final_asr, 2),
                f"Last-{tail_rounds} ASR (%)": round(tail_asr, 2),
                "Mean TPR (%)": round(mean_tpr, 2) if not np.isnan(mean_tpr) else None,
                "Mean FPR (%)": round(mean_fpr, 2) if not np.isnan(mean_fpr) else None,
                "Mean DACC (%)": round(mean_dacc, 2) if not np.isnan(mean_dacc) else None,
                "CAD (%)": round(cad, 2),
            })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)

    # Also write a readable Markdown table
    md_lines = ["| " + " | ".join(summary_df.columns) + " |"]
    md_lines.append("| " + " | ".join(["---"] * len(summary_df.columns)) + " |")
    for _, r in summary_df.iterrows():
        vals = ["-" if pd.isna(v) else str(v) for v in r.values]
        md_lines.append("| " + " | ".join(vals) + " |")
    (output_dir / "summary_metrics.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot server-side defense comparison line charts from BackFed CSV outputs."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more BackFed output directories (e.g., outputs/cifar10_resnet18_iid_data_poison).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save plots & summary tables. Defaults to plotting/figures/<first_input_name>.",
    )
    parser.add_argument(
        "--attacks",
        nargs="+",
        default=None,
        help="Optional list of attack names to include (e.g., badnets iba distributed a3fl 3dfed).",
    )
    parser.add_argument(
        "--defenses",
        nargs="+",
        default=None,
        help="Optional list of defense names to include and their legend order.",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=1,
        help="Rolling-mean window for ACC/ASR curves (1 = raw curves, e.g. 5 = light smoothing).",
    )
    parser.add_argument(
        "--det-window",
        type=int,
        default=10,
        help="Rolling-mean window for detection TPR/FPR curves (default: 10).",
    )
    parser.add_argument(
        "--min-rounds",
        type=int,
        default=5,
        help="Skip runs with fewer than this many logged rounds (default: 5).",
    )
    parser.add_argument(
        "--format",
        nargs="+",
        default=["png"],
        choices=["png", "pdf", "svg"],
        help="Image output format(s) (default: png).",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI (default: 300).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_matplotlib_style()

    input_paths = [Path(p).resolve() for p in args.input]
    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        default_name = input_paths[0].name
        output_dir = (Path(__file__).resolve().parent / "figures" / default_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(
        input_dirs=input_paths,
        min_rounds=args.min_rounds,
        attack_filter=args.attacks,
        defense_filter=args.defenses,
    )

    if not runs:
        print("[ERROR] No valid BackFed CSV runs found in the specified input path(s).")
        raise SystemExit(1)

    print(f"[INFO] Discovered {len(runs)} attack scenario(s):")
    for attack_key in sorted(runs.keys()):
        d_list = ordered_defenses(list(runs[attack_key].keys()), args.defenses)
        print(f"       - {attack_key}: {', '.join(d_list)}")
        plot_single_attack_acc_asr(
            attack_key=attack_key,
            defense_map=runs[attack_key],
            output_dir=output_dir,
            formats=args.format,
            dpi=args.dpi,
            smooth=args.smooth,
            defense_order=args.defenses,
        )
        plot_single_attack_detection(
            attack_key=attack_key,
            defense_map=runs[attack_key],
            output_dir=output_dir,
            formats=args.format,
            dpi=args.dpi,
            det_window=args.det_window,
            defense_order=args.defenses,
        )

    plot_overview_grid(
        runs=runs,
        output_dir=output_dir,
        formats=args.format,
        dpi=args.dpi,
        smooth=args.smooth,
        defense_order=args.defenses,
    )

    summary_df = export_summary_tables(runs, output_dir, args.defenses)
    print("\n=== Summary Metrics ===")
    print(summary_df.to_string(index=False))
    print(f"\n[DONE] Saved figures & summary tables to: {output_dir}")


if __name__ == "__main__":
    main()
