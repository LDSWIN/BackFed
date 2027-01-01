#!/usr/bin/env python3
"""
Publication-grade (Nature / top-tier ML & Security venue style) plotting tool
for comparing server-side defenses under the same attack in BackFed.

Generates (in both 300 DPI PNG and editable TrueType PDF):
  1. Per-attack 2-panel Clean ACC & Backdoor ASR curves (`<attack>_acc_asr.{png,pdf}`)
  2. Multi-attack overview curve grid (`overview_acc_asr.{png,pdf}`)
  3. Dual annotated Defense x Attack Heatmap (`heatmap_acc_asr.{png,pdf}`)
  4. ACC vs. ASR Pareto trade-off scatter with Ideal Defense Zone (`tradeoff_acc_asr.{png,pdf}`)
  5. Optional detection TPR/FPR curves (disabled when `--no-detection` is passed)
  6. Summary tables (`summary_metrics.csv` and `summary_metrics.md`)

Example usage:
  python plotting/plot_defenses.py \
      --input outputs/cifar10_resnet18_iid_data_poison \
      --no-detection --format png pdf
"""

import argparse
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import yaml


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
    "deepsight",
    "alignins",
    "flame",
    "rflbat",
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
    "waveattack": "WaveAttack",
    "siba": "SIBA",
    "distributed": "DBA",
    "centralized": "Centralized",
    "a3fl": "A3FL",
    "edge_case": "Edge-Case",
    "cerberus": "CerP",
    "chameleon": "Chameleon",
    "anticipate": "Anticipate",
    "neurotoxin": "Neurotoxin",
    "3dfed": "3DFed",
}

ATTACK_DEFAULT_ORDER: List[str] = [
    "badnets",
    "distributed",
    "a3fl",
    "iba",
    "waveattack",
    "siba",
    "chameleon_badnets",
    "anticipate_badnets",
    "neurotoxin_badnets",
    "3dfed_badnets",
]

# Nature Publishing Group (NPG) / scientific colorblind-safe palette with visual hierarchy
DEFENSE_STYLES: Dict[str, Dict] = {
    "mars":              {"color": "#DC0000", "linestyle": "-",  "marker": "o", "linewidth": 2.35, "alpha": 1.00, "zorder": 12, "halo": True},
    "deepsight":         {"color": "#00A087", "linestyle": "-",  "marker": "s", "linewidth": 1.95, "alpha": 0.96, "zorder": 10, "halo": True},
    "alignins":          {"color": "#3C5488", "linestyle": "-",  "marker": "^", "linewidth": 1.95, "alpha": 0.96, "zorder": 10, "halo": True},
    "flame":             {"color": "#0072B2", "linestyle": "-",  "marker": "D", "linewidth": 1.75, "alpha": 0.92, "zorder": 8,  "halo": False},
    "rflbat":            {"color": "#E69F00", "linestyle": "--", "marker": "v", "linewidth": 1.60, "alpha": 0.90, "zorder": 7,  "halo": False},
    "unweighted_fedavg": {"color": "#3B3B3B", "linestyle": (0, (4, 2)), "marker": "x", "linewidth": 1.75, "alpha": 0.92, "zorder": 6, "halo": False},
    "coordinate_median": {"color": "#8C510A", "linestyle": ":",  "marker": "P", "linewidth": 1.55, "alpha": 0.88, "zorder": 5,  "halo": False},
    "geometric_median":  {"color": "#CC79A7", "linestyle": "-.", "marker": "X", "linewidth": 1.45, "alpha": 0.85, "zorder": 4,  "halo": False},
    "foolsgold":         {"color": "#7FBC41", "linestyle": "--", "marker": "<", "linewidth": 1.45, "alpha": 0.85, "zorder": 4,  "halo": False},
    "norm_clipping":     {"color": "#4DBBD5", "linestyle": ":",  "marker": ">", "linewidth": 1.50, "alpha": 0.86, "zorder": 4,  "halo": False},
    "weakdp":            {"color": "#7E6148", "linestyle": "-.", "marker": "d", "linewidth": 1.55, "alpha": 0.88, "zorder": 5,  "halo": False},
    "indicator":         {"color": "#1B9E77", "linestyle": "-",  "marker": "h", "linewidth": 1.70, "alpha": 0.90, "zorder": 7,  "halo": False},
    "fldetector":        {"color": "#B2182B", "linestyle": ":",  "marker": "p", "linewidth": 1.50, "alpha": 0.85, "zorder": 5,  "halo": False},
}

FALLBACK_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
FALLBACK_LINESTYLES = ["-", "--", "-.", ":"]
FALLBACK_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<"]


def setup_nature_style() -> None:
    """Configure clean Nature / top-tier scientific journal Matplotlib defaults."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 8.0,
        "axes.labelsize": 10.5,
        "axes.labelweight": "normal",
        "axes.labelcolor": "#1A1A1A",
        "axes.edgecolor": "#2B2B2B",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "xtick.color": "#2B2B2B",
        "ytick.color": "#2B2B2B",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 9.0,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.columnspacing": 1.3,
        "legend.handletextpad": 0.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,  # Editable TrueType fonts in PDF (Nature / IEEE standard)
        "ps.fonttype": 42,
    })


def style_axes(ax: plt.Axes) -> None:
    ax.yaxis.grid(True, linestyle="--", linewidth=0.55, color="#DCDCDC", alpha=0.85, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.08) -> None:
    """Add Nature-style lowercase bold panel label (a, b, c, ...)."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color="#111111",
        va="top",
        ha="left",
    )


def get_defense_style(defense: str, fallback_idx: int) -> Dict:
    if defense in DEFENSE_STYLES:
        return DEFENSE_STYLES[defense]
    return {
        "color": FALLBACK_COLORS[fallback_idx % len(FALLBACK_COLORS)],
        "linestyle": FALLBACK_LINESTYLES[fallback_idx % len(FALLBACK_LINESTYLES)],
        "marker": FALLBACK_MARKERS[fallback_idx % len(FALLBACK_MARKERS)],
        "linewidth": 1.5,
        "alpha": 0.88,
        "zorder": 4,
        "halo": False,
    }


def format_attack_key(model_poison: str, data_poison: str, no_attack: bool = False) -> Tuple[str, str]:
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
    dataset = meta.get("dataset", "")
    model = meta.get("model", "")
    partitioner = str(meta.get("partitioner", "")).lower()
    alpha = meta.get("alpha", None)
    if partitioner == "uniform":
        dist = "IID"
    elif partitioner == "dirichlet" and alpha is not None:
        dist = f"Non-IID (α={alpha})"
    elif partitioner:
        dist = partitioner
    else:
        dist = ""
    return " · ".join(x for x in [dataset, model, dist] if x)


def parse_run_metadata(run_dir: Path) -> Optional[Dict]:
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

    clean_name = re.sub(r"^\d+_", "", run_dir.name)
    m_clean = re.match(r"^(.+?)_no_attack$", clean_name)
    if m_clean:
        return {
            "aggregator": m_clean.group(1).lower(),
            "model_poison_method": "base",
            "data_poison_method": "none",
            "no_attack": True,
            "dataset": "",
            "model": "",
            "partitioner": "",
            "alpha": None,
            "poison_start_round": None,
            "poison_end_round": None,
        }

    m = re.match(r"^(.+?)_(base|chameleon|neurotoxin|anticipate|cerberus|3dfed)_(.+)$", clean_name)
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


def ordered_attacks(attacks: List[str]) -> List[str]:
    rank = {a: i for i, a in enumerate(ATTACK_DEFAULT_ORDER)}
    return sorted(attacks, key=lambda a: (rank.get(a, 999), a))


def smooth_series(values: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return values
    return values.ewm(span=window, adjust=False).mean()


def compute_smart_acc_ylim(defense_maps: List[Dict[str, Dict]]) -> Tuple[float, float]:
    """Compute a crisp y-axis window for Clean ACC so differences between 70%-95% are clearly visible."""
    min_acc = 100.0
    for dmap in defense_maps:
        for entry in dmap.values():
            df = entry["df"]
            if "test_clean_acc" in df.columns and len(df) > 0:
                val = float(df["test_clean_acc"].min() * 100.0)
                if val < min_acc:
                    min_acc = val
    low = max(0.0, math.floor((min_acc - 3.0) / 5.0) * 5.0)
    low = min(low, 80.0)
    return (low, 100.5)


def plot_curve(ax: plt.Axes, rounds: pd.Series, y_raw: pd.Series, style: Dict, label: str, smooth: int, compact: bool = False):
    y_plot = smooth_series(y_raw, smooth)
    lw = style["linewidth"] * (0.88 if compact else 1.0)
    markevery = max(1, len(rounds) // (6 if compact else 8))
    ms = (4.6 if style.get("halo") else 3.6) if compact else (5.6 if style.get("halo") else 4.2)

    if smooth > 1:
        ax.plot(
            rounds, y_raw,
            color=style["color"],
            linewidth=0.75,
            alpha=0.14,
            zorder=max(1, style["zorder"] - 2),
        )

    effects = (
        [pe.Stroke(linewidth=lw + 1.3, foreground="white", alpha=0.85), pe.Normal()]
        if style.get("halo")
        else None
    )

    line, = ax.plot(
        rounds,
        y_plot,
        label=label,
        color=style["color"],
        linestyle=style["linestyle"],
        linewidth=lw,
        alpha=style["alpha"],
        marker=style["marker"],
        markersize=ms,
        markerfacecolor=style["color"],
        markeredgecolor="white",
        markeredgewidth=0.65,
        markevery=markevery,
        zorder=style["zorder"],
        path_effects=effects,
    )
    return line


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
    acc_ylim = compute_smart_acc_ylim([defense_map])

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.35), dpi=dpi)
    ax_acc, ax_asr = axes
    for ax in axes:
        style_axes(ax)

    for idx, defense in enumerate(defenses):
        entry = defense_map[defense]
        df = entry["df"]
        style = get_defense_style(defense, idx)
        label = DEFENSE_DISPLAY_NAMES.get(defense, defense)
        rounds = df["round"]

        if "test_clean_acc" in df.columns:
            plot_curve(ax_acc, rounds, df["test_clean_acc"] * 100.0, style, label, smooth)
        if "test_backdoor_acc" in df.columns:
            plot_curve(ax_asr, rounds, df["test_backdoor_acc"] * 100.0, style, label, smooth)

    poison_end = first_entry["meta"].get("poison_end_round")
    max_round = max(int(e["df"]["round"].max()) for e in defense_map.values())
    min_round = min(int(e["df"]["round"].min()) for e in defense_map.values())
    if poison_end is not None and min_round <= int(poison_end) < max_round:
        for ax in axes:
            ax.axvline(int(poison_end), color="#333333", linestyle=":", linewidth=1.1, alpha=0.8)
            ax.text(
                int(poison_end), 0.97, " Attack stops",
                transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=8.5, color="#333333",
            )

    ax_acc.set_title("Main Task Accuracy (ACC ↑)")
    ax_acc.set_xlabel("Communication Round")
    ax_acc.set_ylabel("Clean Accuracy (%)")
    ax_acc.set_ylim(*acc_ylim)
    ax_acc.yaxis.set_major_locator(mticker.MaxNLocator(6))
    add_panel_label(ax_acc, "a", x=-0.12, y=1.10)

    ax_asr.set_title("Attack Success Rate (ASR ↓)")
    ax_asr.set_xlabel("Communication Round")
    ax_asr.set_ylabel("Attack Success Rate (%)")
    ax_asr.set_ylim(-2.5, 103.5)
    ax_asr.set_yticks([0, 20, 40, 60, 80, 100])
    add_panel_label(ax_asr, "b", x=-0.12, y=1.10)

    handles, labels = ax_acc.get_legend_handles_labels()
    ncol = min(len(labels), 6)
    legend_rows = math.ceil(len(labels) / ncol)
    top_rect = 0.89 if legend_rows <= 1 else 0.845
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935 if legend_rows <= 1 else 0.925),
        ncol=ncol,
        frameon=False,
    )

    title_suffix = f"  |  {scenario_label}" if scenario_label else ""
    fig.suptitle(f"{attack_title}{title_suffix}", fontsize=12.5, fontweight="bold", color="#111111", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, top_rect], w_pad=2.4)

    for ext in formats:
        fig.savefig(output_dir / f"{attack_key}_acc_asr.{ext}", dpi=dpi)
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
    ad_defenses = [
        d for d in ordered_defenses(list(defense_map.keys()), defense_order)
        if "TPR" in defense_map[d]["df"].columns and defense_map[d]["df"]["TPR"].notna().any()
    ]
    if not ad_defenses:
        return

    first_entry = defense_map[ad_defenses[0]]
    attack_title = first_entry["attack_title"]
    scenario_label = format_scenario_label(first_entry["meta"])

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), dpi=dpi)
    ax_tpr, ax_fpr = axes
    for ax in axes:
        style_axes(ax)

    for idx, defense in enumerate(ad_defenses):
        df = defense_map[defense]["df"]
        valid = df[df["TPR"].notna()].copy()
        style = get_defense_style(defense, idx)
        label = DEFENSE_DISPLAY_NAMES.get(defense, defense)
        rounds = valid["round"]

        plot_curve(ax_tpr, rounds, valid["TPR"] * 100.0, style, label, det_window)
        if "TNR" in valid.columns and valid["TNR"].notna().any():
            plot_curve(ax_fpr, rounds, (1.0 - valid["TNR"]) * 100.0, style, label, det_window)

    ax_tpr.set_title("True Positive Rate (TPR ↑)")
    ax_tpr.set_xlabel("Communication Round")
    ax_tpr.set_ylabel("TPR (%)")
    ax_tpr.set_ylim(-3, 104)
    add_panel_label(ax_tpr, "a", x=-0.12, y=1.10)

    ax_fpr.set_title("False Positive Rate (FPR ↓)")
    ax_fpr.set_xlabel("Communication Round")
    ax_fpr.set_ylabel("FPR = 1 - TNR (%)")
    ax_fpr.set_ylim(-3, 104)
    add_panel_label(ax_fpr, "b", x=-0.12, y=1.10)

    handles, labels = ax_tpr.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=min(len(labels), 6), frameon=False)
    title_suffix = f"  |  {scenario_label}" if scenario_label else ""
    fig.suptitle(f"Detection Performance — {attack_title}{title_suffix}", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.82], w_pad=2.4)

    for ext in formats:
        fig.savefig(output_dir / f"{attack_key}_detection.{ext}", dpi=dpi)
    plt.close(fig)


def plot_overview_grid(
    runs: Dict[str, Dict[str, Dict]],
    output_dir: Path,
    formats: List[str],
    dpi: int,
    smooth: int,
    defense_order: Optional[List[str]],
) -> None:
    """Nature-style multi-attack overview curve grid (up to 4 attacks per row pair)."""
    attack_keys = ordered_attacks(list(runs.keys()))
    if len(attack_keys) < 2:
        return

    all_defenses = ordered_defenses(
        sorted({d for dmap in runs.values() for d in dmap.keys()}), defense_order
    )
    n_attacks = len(attack_keys)
    n_cols = min(4, n_attacks)
    n_groups = math.ceil(n_attacks / n_cols)
    n_rows = n_groups * 2

    acc_ylim = compute_smart_acc_ylim([runs[k] for k in attack_keys])
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.55 * n_cols, 3.05 * n_rows + 0.9),
        dpi=dpi,
        squeeze=False,
    )

    legend_handles = {}
    first_meta = next(iter(runs[attack_keys[0]].values()))["meta"]
    scenario_label = format_scenario_label(first_meta)
    panel_idx = 0

    for g in range(n_groups):
        for c in range(n_cols):
            idx_a = g * n_cols + c
            ax_acc = axes[g * 2, c]
            ax_asr = axes[g * 2 + 1, c]

            if idx_a >= n_attacks:
                ax_acc.set_visible(False)
                ax_asr.set_visible(False)
                continue

            attack_key = attack_keys[idx_a]
            dmap = runs[attack_key]
            attack_title = next(iter(dmap.values()))["attack_title"]
            style_axes(ax_acc)
            style_axes(ax_asr)

            for idx, defense in enumerate(all_defenses):
                if defense not in dmap:
                    continue
                df = dmap[defense]["df"]
                style = get_defense_style(defense, idx)
                label = DEFENSE_DISPLAY_NAMES.get(defense, defense)
                rounds = df["round"]

                if "test_clean_acc" in df.columns:
                    line = plot_curve(ax_acc, rounds, df["test_clean_acc"] * 100.0, style, label, smooth, compact=True)
                    legend_handles[label] = line
                if "test_backdoor_acc" in df.columns:
                    plot_curve(ax_asr, rounds, df["test_backdoor_acc"] * 100.0, style, label, smooth, compact=True)

            letter = chr(ord("a") + panel_idx)
            panel_idx += 1
            ax_acc.set_title(attack_title, fontsize=11.0, fontweight="bold")
            add_panel_label(ax_acc, letter, x=-0.13, y=1.14)
            ax_acc.set_ylim(*acc_ylim)
            ax_acc.yaxis.set_major_locator(mticker.MaxNLocator(5))
            ax_acc.tick_params(labelbottom=False)

            ax_asr.set_ylim(-2.5, 103.5)
            ax_asr.set_yticks([0, 25, 50, 75, 100])
            ax_asr.set_xlabel("Round", fontsize=9.5)

            if c == 0:
                ax_acc.set_ylabel("Clean ACC (%) ↑", fontsize=9.8)
                ax_asr.set_ylabel("Backdoor ASR (%) ↓", fontsize=9.8)
            else:
                ax_acc.tick_params(labelleft=False)
                ax_asr.tick_params(labelleft=False)

    ordered_labels = [
        DEFENSE_DISPLAY_NAMES.get(d, d)
        for d in all_defenses
        if DEFENSE_DISPLAY_NAMES.get(d, d) in legend_handles
    ]
    handles = [legend_handles[lbl] for lbl in ordered_labels]
    ncol = min(len(ordered_labels), 6)
    legend_rows = math.ceil(len(ordered_labels) / ncol)
    top_margin = 0.91 if (n_rows == 2 and legend_rows == 1) else (0.87 if n_rows == 2 else 0.92)

    fig.legend(
        handles,
        ordered_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955 if n_rows == 2 else 0.968),
        ncol=ncol,
        frameon=False,
    )

    title_suffix = f"  |  {scenario_label}" if scenario_label else ""
    fig.suptitle(
        f"Server-Side Backdoor Defense Performance Across Attacks{title_suffix}",
        fontsize=13.0,
        fontweight="bold",
        color="#111111",
        y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, top_margin], h_pad=1.1, w_pad=0.9)

    for ext in formats:
        fig.savefig(output_dir / f"overview_acc_asr.{ext}", dpi=dpi)
    plt.close(fig)


def plot_dual_heatmap(
    runs: Dict[str, Dict[str, Dict]],
    output_dir: Path,
    formats: List[str],
    dpi: int,
    defense_order: Optional[List[str]],
    tail_rounds: int = 20,
) -> None:
    """
    Nature-style dual annotated heatmap (Panel a: Mean Clean ACC ↑, Panel b: Mean Backdoor ASR ↓)
    averaged over the last `tail_rounds` rounds for every (Defense, Attack) pair.
    """
    attack_keys = ordered_attacks(list(runs.keys()))
    all_defenses = ordered_defenses(
        sorted({d for dmap in runs.values() for d in dmap.keys()}), defense_order
    )
    if not attack_keys or not all_defenses:
        return

    n_def = len(all_defenses)
    n_atk = len(attack_keys)
    acc_mat = np.full((n_def, n_atk), np.nan, dtype=float)
    asr_mat = np.full((n_def, n_atk), np.nan, dtype=float)

    attack_titles = []
    for j, a_key in enumerate(attack_keys):
        dmap = runs[a_key]
        attack_titles.append(next(iter(dmap.values()))["attack_title"])
        for i, defense in enumerate(all_defenses):
            if defense not in dmap:
                continue
            df = dmap[defense]["df"].tail(min(tail_rounds, len(dmap[defense]["df"])))
            if "test_clean_acc" in df.columns:
                acc_mat[i, j] = float(df["test_clean_acc"].mean() * 100.0)
            if "test_backdoor_acc" in df.columns:
                asr_mat[i, j] = float(df["test_backdoor_acc"].mean() * 100.0)

    def_labels = [DEFENSE_DISPLAY_NAMES.get(d, d) for d in all_defenses]
    first_meta = next(iter(runs[attack_keys[0]].values()))["meta"]
    scenario_label = format_scenario_label(first_meta)

    # Custom Nature-inspired perceptually smooth colormaps
    cmap_acc = LinearSegmentedColormap.from_list("npg_acc", ["#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#084594"])
    cmap_asr = LinearSegmentedColormap.from_list("npg_asr", ["#EDF8F4", "#FEE8C8", "#FDBB84", "#EF6548", "#B30000"])
    cmap_acc.set_bad(color="#F2F2F2")
    cmap_asr.set_bad(color="#F2F2F2")

    fig_w = max(10.5, 1.35 * n_atk * 2 + 3.2)
    fig_h = max(4.6, 0.44 * n_def + 1.8)
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h), dpi=dpi)

    panels = [
        (axes[0], acc_mat, cmap_acc, 70.0, 95.0, f"Main Task Accuracy (Last-{tail_rounds} Avg ACC ↑, %)", "a", True),
        (axes[1], asr_mat, cmap_asr, 0.0, 100.0, f"Backdoor Attack Success Rate (Last-{tail_rounds} Avg ASR ↓, %)", "b", False),
    ]

    for ax, mat, cmap, vmin, vmax, title, letter, is_acc in panels:
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        add_panel_label(ax, letter, x=-0.16 if is_acc else -0.08, y=1.10)

        ax.set_xticks(range(n_atk))
        ax.set_xticklabels(attack_titles, rotation=24, ha="right", fontsize=9.2)
        ax.set_yticks(range(n_def))
        if is_acc:
            ax.set_yticklabels(def_labels, fontsize=9.5)
        else:
            ax.set_yticklabels([])

        # Crisp white cell borders (Nature heatmap signature)
        ax.set_xticks(np.arange(-0.5, n_atk, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_def, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Highlight MARS row subtly
        if "mars" in all_defenses:
            mars_row = all_defenses.index("mars")
            rect = plt.Rectangle(
                (-0.5, mars_row - 0.5), n_atk, 1.0,
                fill=False, edgecolor="#111111", linewidth=1.4, zorder=5,
            )
            ax.add_patch(rect)

        for i in range(n_def):
            for j in range(n_atk):
                val = mat[i, j]
                if np.isnan(val):
                    ax.text(j, i, "—", ha="center", va="center", color="#999999", fontsize=9.0)
                else:
                    norm_v = (val - vmin) / max(vmax - vmin, 1e-6)
                    txt_color = "white" if norm_v > 0.62 else "#1A1A1A"
                    weight = "bold" if all_defenses[i] == "mars" else "normal"
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight=weight)

        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
        cbar.outline.set_linewidth(0.6)
        cbar.ax.tick_params(labelsize=8.5)

    title_suffix = f"  |  {scenario_label}" if scenario_label else ""
    fig.suptitle(f"Defense Performance Matrix Across Attacks{title_suffix}", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout(w_pad=1.8)

    for ext in formats:
        fig.savefig(output_dir / f"heatmap_acc_asr.{ext}", dpi=dpi)
    plt.close(fig)


def plot_acc_asr_tradeoff(
    runs: Dict[str, Dict[str, Dict]],
    output_dir: Path,
    formats: List[str],
    dpi: int,
    defense_order: Optional[List[str]],
    tail_rounds: int = 20,
) -> None:
    """
    Nature-style ACC vs. ASR Pareto trade-off scatter plot (averaged across all available attacks per defense),
    highlighting the Ideal Defense Zone (top-left: high Clean ACC, low Backdoor ASR).
    """
    attack_keys = ordered_attacks(list(runs.keys()))
    all_defenses = ordered_defenses(
        sorted({d for dmap in runs.values() for d in dmap.keys()}), defense_order
    )
    if len(all_defenses) < 2:
        return

    stats = []
    for idx, defense in enumerate(all_defenses):
        accs, asrs = [], []
        for a_key in attack_keys:
            if defense not in runs[a_key]:
                continue
            df = runs[a_key][defense]["df"].tail(min(tail_rounds, len(runs[a_key][defense]["df"])))
            if "test_clean_acc" in df.columns and "test_backdoor_acc" in df.columns:
                accs.append(float(df["test_clean_acc"].mean() * 100.0))
                asrs.append(float(df["test_backdoor_acc"].mean() * 100.0))
        if accs:
            stats.append({
                "defense": defense,
                "label": DEFENSE_DISPLAY_NAMES.get(defense, defense),
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs)),
                "asr_mean": float(np.mean(asrs)),
                "asr_std": float(np.std(asrs)),
                "n_attacks": len(accs),
                "style": get_defense_style(defense, idx),
            })

    if not stats:
        return

    first_meta = next(iter(runs[attack_keys[0]].values()))["meta"]
    scenario_label = format_scenario_label(first_meta)

    fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=dpi)
    style_axes(ax)
    ax.xaxis.grid(True, linestyle="--", linewidth=0.55, color="#DCDCDC", alpha=0.85, zorder=0)

    min_acc = min(s["acc_mean"] for s in stats)
    y_low = max(50.0, math.floor((min_acc - 3.0) / 5.0) * 5.0)
    ax.set_xlim(-4.0, 105.0)
    ax.set_ylim(y_low, 96.5)

    # Shaded Ideal Defense Zone (top-left: ASR <= 15%, ACC >= 90%)
    ideal_box = FancyBboxPatch(
        (-2.5, 89.5), 18.0, 6.2,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#E8F5E9", edgecolor="#00A087", linewidth=1.0, linestyle="--", alpha=0.65, zorder=1,
    )
    ax.add_patch(ideal_box)
    ax.text(
        6.5, 95.1, "Ideal Defense\nZone",
        ha="center", va="top", fontsize=8.3, fontweight="bold", color="#00695C", linespacing=1.15,
    )

    # Scatter all points first (skip white edgecolors for unfilled markers like 'x')
    for s in stats:
        st = s["style"]
        size = 140 if s["defense"] == "mars" else 92
        scatter_kwargs = dict(
            s=size,
            color=st["color"],
            marker=st["marker"],
            zorder=st["zorder"],
        )
        if st["marker"] not in {"x", "+", "|", "_"}:
            scatter_kwargs["edgecolors"] = "white"
            scatter_kwargs["linewidths"] = 1.0
        else:
            scatter_kwargs["linewidths"] = 2.0
        ax.scatter(s["asr_mean"], s["acc_mean"], **scatter_kwargs)

    # Iterative collision-free label placement in data coordinates
    y_span = 96.5 - y_low
    min_dy = y_span * 0.058  # Minimum vertical separation between labels
    min_dx = 22.0            # Horizontal proximity threshold for label-label collision
    marker_dy = y_span * 0.050

    label_positions = []
    # Initial anchor positions: push right-edge points to the left, others slightly right/above
    for s in sorted(stats, key=lambda item: (-item["acc_mean"], item["asr_mean"])):
        x0, y0 = s["asr_mean"], s["acc_mean"]
        lbl_text = s["label"] if s["n_attacks"] == len(attack_keys) else f"{s['label']} ({s['n_attacks']}/{len(attack_keys)})"
        est_w = max(8.0, len(lbl_text) * 1.15)
        if x0 > 78.0:
            lx, ly, ha = x0 - 4.5, y0, "right"
        elif x0 < 18.0:
            lx, ly, ha = x0 + 3.2, y0, "left"
        else:
            lx, ly, ha = x0 + 3.2, y0 + 0.25, "left"
        label_positions.append({"s": s, "lx": lx, "ly": ly, "ha": ha, "w": est_w, "text": lbl_text})

    # Separate overlapping labels AND prevent labels from colliding with other scatter markers
    for _ in range(35):
        changed = False
        # 1. Repel label away from any OTHER data marker inside its horizontal span
        for lp in label_positions:
            x_min = lp["lx"] - lp["w"] if lp["ha"] == "right" else lp["lx"]
            x_max = lp["lx"] if lp["ha"] == "right" else lp["lx"] + lp["w"]
            for other in stats:
                if other["defense"] == lp["s"]["defense"]:
                    continue
                px, py = other["asr_mean"], other["acc_mean"]
                if (x_min - 2.0) <= px <= (x_max + 2.0) and abs(lp["ly"] - py) < marker_dy:
                    if lp["ly"] >= py:
                        lp["ly"] = min(96.0, py + marker_dy)
                    else:
                        lp["ly"] = max(y_low + 0.8, py - marker_dy)
                    changed = True

        # 2. Repel overlapping label pairs
        for i in range(len(label_positions)):
            for j in range(i + 1, len(label_positions)):
                a, b = label_positions[i], label_positions[j]
                if abs(a["lx"] - b["lx"]) < min_dx and abs(a["ly"] - b["ly"]) < min_dy:
                    mid = 0.5 * (a["ly"] + b["ly"])
                    if a["s"]["acc_mean"] >= b["s"]["acc_mean"]:
                        a["ly"] = min(96.0, mid + min_dy * 0.55)
                        b["ly"] = max(y_low + 0.8, mid - min_dy * 0.55)
                    else:
                        b["ly"] = min(96.0, mid + min_dy * 0.55)
                        a["ly"] = max(y_low + 0.8, mid - min_dy * 0.55)
                    changed = True
        if not changed:
            break

    for lp in label_positions:
        s = lp["s"]
        lbl_text = lp["text"]
        dist_moved = math.hypot((lp["lx"] - s["asr_mean"]) / 100.0, (lp["ly"] - s["acc_mean"]) / y_span)
        ax.annotate(
            lbl_text,
            xy=(s["asr_mean"], s["acc_mean"]),
            xytext=(lp["lx"], lp["ly"]),
            textcoords="data",
            fontsize=8.8,
            fontweight="bold" if s["defense"] in {"mars", "deepsight", "alignins"} else "normal",
            color="#111111",
            ha=lp["ha"],
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.7, "shrinkA": 2, "shrinkB": 4} if dist_moved > 0.035 else None,
            zorder=15,
        )

    ax.set_xlabel(f"Mean Backdoor Attack Success Rate — Last-{tail_rounds} Rounds (%, ↓ Better)")
    ax.set_ylabel(f"Mean Main Task Accuracy — Last-{tail_rounds} Rounds (%, ↑ Better)")
    title_suffix = f"  |  {scenario_label}" if scenario_label else ""
    ax.set_title(f"Utility–Robustness Trade-off Across {len(attack_keys)} Attacks{title_suffix}", fontsize=11.8, fontweight="bold", pad=10)
    fig.tight_layout()

    for ext in formats:
        fig.savefig(output_dir / f"tradeoff_acc_asr.{ext}", dpi=dpi)
    plt.close(fig)


def export_summary_tables(
    runs: Dict[str, Dict[str, Dict]],
    output_dir: Path,
    defense_order: Optional[List[str]],
    tail_rounds: int = 20,
) -> pd.DataFrame:
    rows = []
    for attack_key in ordered_attacks(list(runs.keys())):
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

    md_lines = ["| " + " | ".join(summary_df.columns) + " |"]
    md_lines.append("| " + " | ".join(["---"] * len(summary_df.columns)) + " |")
    for _, r in summary_df.iterrows():
        vals = ["-" if pd.isna(v) else str(v) for v in r.values]
        md_lines.append("| " + " | ".join(vals) + " |")
    (output_dir / "summary_metrics.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Nature/top-venue style defense comparison plots from BackFed CSV outputs."
    )
    parser.add_argument("--input", nargs="+", required=True, help="One or more BackFed output directories.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output folder for figures and summary tables.")
    parser.add_argument("--attacks", nargs="+", default=None, help="Optional filter of attack names.")
    parser.add_argument("--defenses", nargs="+", default=None, help="Optional filter & legend order of defenses.")
    parser.add_argument("--smooth", type=int, default=5, help="EMA smoothing span for ACC/ASR curves (1=raw, default=5).")
    parser.add_argument("--det-window", type=int, default=10, help="EMA smoothing span for TPR/FPR curves (default=10).")
    parser.add_argument("--min-rounds", type=int, default=5, help="Skip incomplete runs with fewer than N rounds.")
    parser.add_argument("--no-detection", action="store_true", help="Skip separate TPR/FPR detection figures.")
    parser.add_argument("--format", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"], help="Output format(s).")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI (default=300).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_nature_style()

    input_paths = [Path(p).resolve() for p in args.input]
    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        output_dir = Path(__file__).resolve().parent / "figures" / input_paths[0].name
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(
        input_dirs=input_paths,
        min_rounds=args.min_rounds,
        attack_filter=args.attacks,
        defense_filter=args.defenses,
    )
    if not runs:
        print("[ERROR] No valid BackFed CSV runs found.")
        raise SystemExit(1)

    print(f"[INFO] Discovered {len(runs)} attack scenario(s):")
    for attack_key in ordered_attacks(list(runs.keys())):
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
        if not args.no_detection:
            plot_single_attack_detection(
                attack_key=attack_key,
                defense_map=runs[attack_key],
                output_dir=output_dir,
                formats=args.format,
                dpi=args.dpi,
                det_window=args.det_window,
                defense_order=args.defenses,
            )

    plot_overview_grid(runs, output_dir, args.format, args.dpi, args.smooth, args.defenses)
    plot_dual_heatmap(runs, output_dir, args.format, args.dpi, args.defenses)
    plot_acc_asr_tradeoff(runs, output_dir, args.format, args.dpi, args.defenses)

    summary_df = export_summary_tables(runs, output_dir, args.defenses)
    print(f"\n[DONE] Saved {len(runs)} attack curves + overview + heatmap + tradeoff + tables to: {output_dir}")
    print(f"       Total rows in summary table: {len(summary_df)}")


if __name__ == "__main__":
    main()
