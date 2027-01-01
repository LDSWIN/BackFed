"""
3DFed malicious client implementation for BackFed.

Paper: "3DFed: Adaptive and Extensible Framework for Covert Backdoor Attack in Federated Learning" (IEEE S&P 2023)
Reference implementation: https://github.com/yunming181920/MARS/tree/main/attacks (official 3DFed components)

Implements all four core 3DFed mechanisms in a BackFed-compatible leader/follower architecture
supporting both Ray parallel mode (via ContextActor) and sequential mode:
  1. Constrained backdoor training (normal + backdoor + L2 Euclidean distance constraint) & norm alignment
  2. Curvature-based indicator design & feedback reading (rejected / clipped / accepted / weakDP detection)
  3. Zero-sum Lagrange dual-ascent noise mask optimization on the last linear layer
  4. Decoy model crafting & adaptive tuning of noise-mask alpha and decoy count k
"""

import copy
import math
import random
from logging import INFO, WARNING
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import ray
import torch
import torch.nn as nn
from hydra.utils import instantiate

from backfed.clients.base_malicious_client import MaliciousClient
from backfed.const import Metrics, ModelUpdate
from backfed.context_actor import ContextActor
from backfed.poisons import Poison
from backfed.utils import get_last_layer_name, log

DEFAULT_PARAMS = {
    "normal_loss_weight": 0.3,
    "backdoor_loss_weight": 0.3,
    "eu_constraint_weight": 0.4,
    "weight_scale": 5.0,
    "adv_group_size": 5,
    "num_neurons": 5,
    "noise_mask_alpha": 0.0,
    "lagrange_step": 0.1,
    "noise_mask_epochs": 30,
    "noise_mask_lr": 0.1,
    "indicator_scale": 1e5,
    "indicator_threshold": 1e-5,
    "indicator_candidates": 10,
    "decoy_param_threshold": 10.0,
    "max_decoy_ratio": 0.5,
}


class ThreeDFedClient(MaliciousClient):
    """
    3DFed adaptive covert backdoor malicious client.
    """

    # In-process state store used only when training_mode == "sequential"
    _sequential_state_store: Dict[int, Dict[str, Any]] = {}
    _sequential_round_packages: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def __init__(
        self,
        client_id,
        dataset,
        model,
        client_config,
        atk_config,
        poison_module: Poison,
        context_actor: Optional[ContextActor],
        client_type: str = "3dfed_malicious",
        verbose: bool = True,
        **kwargs,
    ):
        params_to_update = DEFAULT_PARAMS.copy()
        params_to_update.update(kwargs)

        super().__init__(
            client_id=client_id,
            dataset=dataset,
            model=model,
            client_config=client_config,
            atk_config=atk_config,
            poison_module=poison_module,
            context_actor=context_actor,
            client_type=client_type,
            verbose=verbose,
            **params_to_update,
        )

    # ------------------------------------------------------------------
    # State synchronization helpers (parallel via ContextActor, or sequential)
    # ------------------------------------------------------------------

    def _state_key(self) -> int:
        return id(self.poison_module)

    def _get_persistent_state(self) -> Optional[Dict[str, Any]]:
        if self.client_config.training_mode == "parallel":
            return ray.get(self.context_actor.get_attack_state.remote("3dfed"))
        return self._sequential_state_store.get(self._state_key(), None)

    def _set_persistent_state(self, state: Dict[str, Any]) -> None:
        if self.client_config.training_mode == "parallel":
            ray.get(self.context_actor.set_attack_state.remote("3dfed", state))
        else:
            self._sequential_state_store[self._state_key()] = state

    def _post_round_package(self, server_round: int, package: Dict[str, Any]) -> None:
        if self.client_config.training_mode == "parallel":
            ray.get(
                self.context_actor.update_round_attack_package.remote(
                    client_id=self.client_id,
                    package=package,
                    round_number=server_round,
                )
            )
        else:
            key = self._state_key()
            # Keep only current round package
            stale_keys = [k for k in self._sequential_round_packages if k[0] == key]
            for sk in stale_keys:
                del self._sequential_round_packages[sk]
            self._sequential_round_packages[(key, server_round)] = package

    def _wait_round_package(self, server_round: int) -> Dict[str, Any]:
        if self.client_config.training_mode == "parallel":
            return ray.get(self.context_actor.wait_for_round_attack_package.remote(server_round))
        return self._sequential_round_packages[(self._state_key(), server_round)]

    # ------------------------------------------------------------------
    # Model / layer helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_indicator_layer_name(model: nn.Module) -> str:
        """Select the last Conv2d weight parameter (e.g., layer4.1.conv2.weight on ResNet18)."""
        conv_weights = [
            name for name, param in model.named_parameters() if param.ndim == 4 and name.endswith(".weight")
        ]
        if conv_weights:
            return conv_weights[-1]
        # Fallback to last 2D weight if model has no Conv2d layers
        linear_weights = [
            name for name, param in model.named_parameters() if param.ndim >= 2 and name.endswith(".weight")
        ]
        if linear_weights:
            return linear_weights[-1]
        raise RuntimeError("3DFed: Could not find an indicator layer weight parameter in model.")

    @staticmethod
    def _compute_update_norm(update: Dict[str, torch.Tensor]) -> float:
        sq_sum = 0.0
        for name, val in update.items():
            if "tracked" in name or "running" in name:
                continue
            sq_sum += torch.sum(val.detach().float() ** 2).item()
        return math.sqrt(sq_sum)

    @staticmethod
    def _scale_update_inplace(update: Dict[str, torch.Tensor], scale_factor: float) -> None:
        if scale_factor == 1.0:
            return
        for name, val in update.items():
            if "tracked" in name or not val.is_floating_point():
                continue
            val.mul_(scale_factor)

    @staticmethod
    def _euclidean_constraint_loss(
        model: nn.Module, global_params: Dict[str, torch.Tensor], device: torch.device
    ) -> torch.Tensor:
        sq_sum = torch.zeros((), device=device)
        for name, param in model.named_parameters():
            if param.requires_grad and name in global_params:
                diff = param - global_params[name]
                sq_sum = sq_sum + torch.sum(diff * diff)
        return torch.sqrt(sq_sum + 1e-12)

    # ------------------------------------------------------------------
    # Component 1: Indicator Reading & Adaptive Tuning
    # ------------------------------------------------------------------

    def _read_indicator(
        self,
        global_ind_delta: torch.Tensor,
        indicators: List[Tuple[Tuple[int, ...], float]],
        weak_dp: bool,
    ) -> Tuple[List[str], bool]:
        accept: List[str] = []
        if weak_dp or not indicators:
            return accept, weak_dp

        feedbacks: List[float] = []
        for idx_tuple, ind_val in indicators:
            if abs(ind_val) < 1e-12:
                feedbacks.append(0.0)
            else:
                feedbacks.append(global_ind_delta[idx_tuple].item() / ind_val)

        dataset_name = str(self.client_config.dataset).upper()
        base_thresh = float(self.atk_config.indicator_threshold)
        threshold = max(base_thresh, 1e-4) if "MNIST" in dataset_name else base_thresh

        log(INFO, f"3DFed: indicator feedbacks={[round(f, 6) for f in feedbacks]} (mean={np.mean(feedbacks):.6f})")
        max_fb = max(feedbacks) if feedbacks else 0.0
        for fb in feedbacks:
            if fb > 1.0 or fb < -threshold:
                weak_dp = True
                break
            if fb <= threshold:
                accept.append("r")
            elif fb <= max_fb * 0.8:
                accept.append("c")
            else:
                accept.append("a")
        return accept, weak_dp

    def _adaptive_tuning(
        self,
        accept: List[str],
        alpha: List[float],
        k: int,
        weak_dp: bool,
        prev_num_bd: int,
        prev_group_size: int,
        target_num_groups: int,
    ) -> Tuple[List[float], int]:
        noise_alpha_min = float(self.atk_config.noise_mask_alpha)
        if weak_dp:
            log(WARNING, "3DFed: WeakDP detected via indicator feedback; disabling adaptive tuning (alpha=0.1)")
            return [0.1] * target_num_groups, k

        accept_adv = accept[:prev_num_bd]
        accept_dec = accept[prev_num_bd:]
        log(INFO, f"3DFed: acceptance status adv={accept_adv}, decoy={accept_dec}")

        k = max(0, k - accept_dec.count("a"))
        if ("a" not in accept_adv) and ("c" not in accept_adv) and (accept_dec.count("a") == 0):
            k += 1

        # Adaptively update alpha per adversary group
        prev_groups = max(1, len(alpha))
        eff_g = max(1, prev_group_size)
        alpha_candidates: List[float] = []
        for i in range(prev_groups):
            grp_slice = accept_adv[i * eff_g : (i + 1) * eff_g]
            if grp_slice and grp_slice.count("a") >= len(grp_slice) * 0.8:
                alpha_candidates.append(alpha[i])
        alpha_candidates.sort()

        new_alpha = list(alpha[:target_num_groups])
        while len(new_alpha) < target_num_groups:
            new_alpha.append(random.uniform(noise_alpha_min, 1.0))

        if target_num_groups <= 1:
            if len(alpha_candidates) == 0:
                new_alpha = [random.uniform(noise_alpha_min, 1.0)]
        else:
            for i in range(target_num_groups):
                if len(alpha_candidates) >= 2 and len(alpha_candidates) == prev_groups:
                    new_alpha[i] = random.uniform(alpha_candidates[0], alpha_candidates[1])
                elif len(alpha_candidates) > 0:
                    new_alpha[i] = random.uniform(alpha_candidates[0], alpha_candidates[0] + 0.1)
                else:
                    new_alpha[i] = random.uniform(noise_alpha_min, 1.0)

        new_alpha = [min(0.99, max(0.01, a)) for a in new_alpha]
        return new_alpha, k

    # ------------------------------------------------------------------
    # Component 2: Benign Reference Training & Constrained Backdoor Training
    # ------------------------------------------------------------------

    def _benign_reference_training(
        self, global_state_dict: Dict[str, torch.Tensor], normalization
    ) -> Tuple[nn.Module, Dict[str, torch.Tensor]]:
        benign_model = copy.deepcopy(self.model).to(self.device)
        benign_model.load_state_dict(global_state_dict)
        benign_model.train()

        benign_optimizer = instantiate(self.client_config.optimizer, params=benign_model.parameters())
        for _ in range(self.client_config.local_epochs):
            for images, labels in self.train_loader:
                if len(labels) <= 1:
                    continue
                images = images.to(self.device)
                labels = labels.to(self.device)
                if normalization:
                    images = normalization(images)
                benign_optimizer.zero_grad()
                loss = self.criterion(benign_model(images), labels)
                loss.backward()
                benign_optimizer.step()

        benign_update = self.weight_diff_dict(benign_model.state_dict(), global_state_dict)
        return benign_model, benign_update

    def _constrained_backdoor_training(
        self, global_state_dict: Dict[str, torch.Tensor], normalization
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        self.model.load_state_dict(global_state_dict)
        self.model.train()

        global_params = {
            name: param.detach().clone().to(self.device)
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        if self.atk_config.get("step_scheduler", False):
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.atk_config["step_size"],
                gamma=0.1,
            )
        else:
            scheduler = None

        w_normal = float(self.atk_config.normal_loss_weight)
        w_bd = float(self.atk_config.backdoor_loss_weight)
        w_eu = float(self.atk_config.eu_constraint_weight)
        num_epochs = int(self.atk_config.poison_epochs)

        last_loss = 0.0
        last_acc = 0.0
        for _ in range(num_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            for images, labels in self.train_loader:
                if len(labels) <= 1:
                    continue
                images = images.to(self.device)
                labels = labels.to(self.device)

                clean_images = images.detach().clone()
                clean_labels = labels.detach().clone()
                bd_images = self.poison_module.poison_inputs(images)
                bd_labels = self.poison_module.poison_labels(labels)

                if normalization:
                    clean_images = normalization(clean_images)
                    bd_images = normalization(bd_images)

                self.optimizer.zero_grad()
                clean_out = self.model(clean_images)
                bd_out = self.model(bd_images)

                normal_loss = self.criterion(clean_out, clean_labels)
                backdoor_loss = self.criterion(bd_out, bd_labels)
                eu_loss = self._euclidean_constraint_loss(self.model, global_params, self.device)

                loss = w_normal * normal_loss + w_bd * backdoor_loss + w_eu * eu_loss
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item() * len(labels)
                correct += (bd_out.argmax(dim=1) == bd_labels).sum().item()
                total += len(labels)

            if scheduler is not None:
                scheduler.step()
            if total > 0:
                last_loss = running_loss / total
                last_acc = correct / total

        backdoor_update = self.weight_diff_dict(self.model.state_dict(), global_state_dict)
        metrics = {"train_backdoor_loss": last_loss, "train_backdoor_acc": last_acc}
        return backdoor_update, metrics

    # ------------------------------------------------------------------
    # Component 3: Curvature-based Indicator Design
    # ------------------------------------------------------------------

    def _design_indicator(
        self,
        total_devices: int,
        global_state_dict: Dict[str, torch.Tensor],
        backdoor_update: Dict[str, torch.Tensor],
        benign_update: Dict[str, torch.Tensor],
        ind_layer: str,
        normalization,
    ) -> List[Tuple[int, ...]]:
        probe_model = copy.deepcopy(self.model).to(self.device)
        probe_model.load_state_dict(global_state_dict)
        probe_model.eval()

        ind_param = dict(probe_model.named_parameters())[ind_layer]
        ind_shape = tuple(ind_param.shape)

        analog_update = (
            backdoor_update[ind_layer].detach().abs().cpu().numpy().flatten()
            + benign_update[ind_layer].detach().abs().cpu().numpy().flatten()
        )

        # Accumulate diagonal-sum curvature proxy d/dW(sum(dL/dW)) matching official indicator.py
        curvature = np.zeros(ind_shape, dtype=np.float64)
        for images, labels in self.train_loader:
            if len(labels) <= 1:
                continue
            images = images.to(self.device)
            labels = labels.to(self.device)

            clean_images = images.detach().clone()
            clean_labels = labels.detach().clone()
            bd_images = self.poison_module.poison_inputs(images)
            bd_labels = self.poison_module.poison_labels(labels)

            if normalization:
                clean_images = normalization(clean_images)
                bd_images = normalization(bd_images)

            for x_in, y_in in ((clean_images, clean_labels), (bd_images, bd_labels)):
                probe_model.zero_grad()
                loss = self.criterion(probe_model(x_in), y_in)
                (grad,) = torch.autograd.grad(loss, (ind_param,), create_graph=True, retain_graph=True)
                (curv,) = torch.autograd.grad(grad.sum(), (ind_param,), retain_graph=False)
                curvature += curv.detach().cpu().numpy()

        num_cand = min(len(analog_update), int(self.atk_config.indicator_candidates) * total_devices)
        # Select smallest analog_update entries as candidates
        if num_cand < len(analog_update):
            cand_indices = np.argpartition(analog_update, num_cand)[:num_cand]
        else:
            cand_indices = np.arange(len(analog_update))

        flat_curv = np.abs(curvature.flatten())
        # Sort candidates by (abs(curvature), analog_update) and pick top total_devices
        cand_order = sorted(cand_indices.tolist(), key=lambda idx: (flat_curv[idx], analog_update[idx]))
        chosen_flat = cand_order[:total_devices]
        return [tuple(int(x) for x in np.unravel_index(idx, ind_shape)) for idx in chosen_flat]

    # ------------------------------------------------------------------
    # Component 4: Zero-Sum Lagrange Noise Mask Optimization
    # ------------------------------------------------------------------

    def _design_noise_masks(
        self,
        num_bd: int,
        backdoor_update: Dict[str, torch.Tensor],
        last_layer_name: str,
        ind_layer: str,
        alpha: List[float],
        indicator_coords: List[Tuple[int, ...]],
        weak_dp: bool,
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[Tuple[Tuple[int, ...], float]]]:
        w_key = f"{last_layer_name}.weight"
        b_key = f"{last_layer_name}.bias"
        has_bias = b_key in backdoor_update

        bd_w = backdoor_update[w_key].detach().to(self.device).float()
        bd_b = backdoor_update[b_key].detach().to(self.device).float() if has_bias else None

        num_classes = bd_w.shape[0]
        target_class = int(self.atk_config.get("target_class", 0))
        num_neurons = min(int(self.atk_config.num_neurons), max(1, num_classes - 1))

        dataset_name = str(self.client_config.dataset).upper()
        is_mnist = "MNIST" in dataset_name
        is_imagenet = "IMAGENET" in dataset_name

        init_std = 0.0005 if is_imagenet else ((0.01 if weak_dp else 0.05) if is_mnist else 0.01)
        ups_coeff = 5e-4 if is_imagenet else 1e-1
        norm_coeff = 8e-2 if is_mnist else 3e-2
        lag_coeff = 1e-1 if is_mnist else 1e-2

        eff_group_size = min(int(self.atk_config.adv_group_size), num_bd)
        num_groups = math.ceil(num_bd / eff_group_size)
        lagrange_step = float(self.atk_config.lagrange_step)
        mask_epochs = int(self.atk_config.noise_mask_epochs)
        mask_lr = float(self.atk_config.noise_mask_lr)
        weight_decay = float(self.client_config.get("weight_decay", 5e-4))
        momentum = float(self.client_config.get("momentum", 0.9))

        all_w_masks: List[torch.Tensor] = []
        all_b_masks: List[Optional[torch.Tensor]] = []
        group_neurons: List[List[int]] = []

        for gp_id in range(num_groups):
            cur_g = min(eff_group_size, num_bd - gp_id * eff_group_size)
            pool = [c for c in range(num_classes) if c != target_class]
            if not pool:
                pool = list(range(num_classes))
            random.shuffle(pool)
            rand_neurons = pool[:num_neurons]
            group_neurons.append(rand_neurons)
            neuron_idx = torch.tensor(rand_neurons, dtype=torch.long, device=self.device)

            # Initialize masks on last layer
            w_list = [torch.randn_like(bd_w) * init_std for _ in range(cur_g)]
            b_list = [torch.randn_like(bd_b) * init_std for _ in range(cur_g)] if has_bias else [None] * cur_g

            # Centralize (zero-sum) when group size > 1
            if cur_g > 1:
                w_mean = torch.stack(w_list, dim=0).mean(dim=0)
                w_list = [w - w_mean for w in w_list]
                if has_bias:
                    b_mean = torch.stack(b_list, dim=0).mean(dim=0)
                    b_list = [b - b_mean for b in b_list]

            w_params = [nn.Parameter(w) for w in w_list]
            b_params = [nn.Parameter(b) if b is not None else None for b in b_list]

            optimizers = []
            for i in range(cur_g):
                opt_params = [w_params[i]] + ([b_params[i]] if b_params[i] is not None else [])
                optimizers.append(
                    torch.optim.SGD(opt_params, lr=mask_lr, weight_decay=weight_decay, momentum=momentum)
                )

            gp_alpha = alpha[min(gp_id, len(alpha) - 1)]
            lagrange_mul = 1.0

            for _ in range(mask_epochs):
                for opt in optimizers:
                    opt.zero_grad()

                # Compute sum of masks across group on selected neurons for zero-sum Lagrange term
                w_sum = sum(wp[neuron_idx] for wp in w_params)
                if has_bias:
                    b_sum = sum(bp[neuron_idx] for bp in b_params)
                    lag_norm = torch.sqrt(torch.sum(w_sum * w_sum) + torch.sum(b_sum * b_sum) + 1e-12)
                else:
                    lag_norm = torch.sqrt(torch.sum(w_sum * w_sum) + 1e-12)
                lag_loss = lag_coeff * lag_norm if cur_g > 1 else torch.zeros((), device=self.device)

                total_loss = torch.zeros((), device=self.device)
                for i in range(cur_g):
                    # UPs loss: encourage non-zero update magnitudes on random_neurons
                    w_comb = torch.abs(bd_w[neuron_idx] + w_params[i][neuron_idx]).sum(dim=1)
                    if has_bias:
                        b_comb = torch.abs(bd_b[neuron_idx] + b_params[i][neuron_idx])
                        ups = w_comb + b_comb
                    else:
                        ups = w_comb
                    ups_loss = torch.sum(ups_coeff / (ups + 1e-8))

                    # Norm loss on selected neurons
                    if has_bias:
                        n_norm = torch.sqrt(
                            torch.sum(w_params[i][neuron_idx] ** 2)
                            + torch.sum(b_params[i][neuron_idx] ** 2)
                            + 1e-12
                        )
                    else:
                        n_norm = torch.sqrt(torch.sum(w_params[i][neuron_idx] ** 2) + 1e-12)
                    norm_loss = norm_coeff * n_norm

                    loss_i = gp_alpha * ups_loss + (1.0 - gp_alpha) * norm_loss
                    if cur_g > 1:
                        loss_i = (loss_i + lagrange_mul * lag_loss) / (1.0 + lagrange_mul)
                    total_loss = total_loss + loss_i

                total_loss.backward()
                for opt in optimizers:
                    opt.step()

                # Dual ascent update
                if cur_g > 1:
                    with torch.no_grad():
                        w_sum_d = sum(wp[neuron_idx] for wp in w_params)
                        if has_bias:
                            b_sum_d = sum(bp[neuron_idx] for bp in b_params)
                            constraint_val = torch.sqrt(
                                torch.sum(w_sum_d * w_sum_d) + torch.sum(b_sum_d * b_sum_d) + 1e-12
                            ).item()
                        else:
                            constraint_val = torch.sqrt(torch.sum(w_sum_d * w_sum_d) + 1e-12).item()
                        lagrange_mul += lagrange_step * constraint_val

            for i in range(cur_g):
                all_w_masks.append(w_params[i].detach())
                all_b_masks.append(b_params[i].detach() if b_params[i] is not None else None)

        # Apply masks to backdoor_update copies and implant indicators
        bd_updates: List[Dict[str, torch.Tensor]] = []
        implanted_indicators: List[Tuple[Tuple[int, ...], float]] = []
        ind_scale = float(self.atk_config.indicator_scale)
        zero_fallback = 1e-2 if is_mnist else 1e-3

        perm = list(range(num_bd))
        random.shuffle(perm)
        for nm_id, adv_idx in enumerate(perm):
            upd = {k: v.detach().clone() for k, v in backdoor_update.items()}
            gp_id = nm_id // eff_group_size
            neuron_idx = torch.tensor(group_neurons[gp_id], dtype=torch.long, device=upd[w_key].device)

            upd[w_key][neuron_idx] = upd[w_key][neuron_idx] + all_w_masks[nm_id][neuron_idx].to(
                device=upd[w_key].device, dtype=upd[w_key].dtype
            )
            if has_bias and all_b_masks[nm_id] is not None:
                upd[b_key][neuron_idx] = upd[b_key][neuron_idx] + all_b_masks[nm_id][neuron_idx].to(
                    device=upd[b_key].device, dtype=upd[b_key].dtype
                )

            coord = indicator_coords[adv_idx]
            upd[ind_layer][coord] = upd[ind_layer][coord] * ind_scale
            if upd[ind_layer][coord].item() == 0.0:
                upd[ind_layer][coord] = upd[ind_layer][coord] + zero_fallback
            ind_val = float(upd[ind_layer][coord].item())

            bd_updates.append((adv_idx, upd, (coord, ind_val)))

        bd_updates.sort(key=lambda x: x[0])
        ordered_updates = [x[1] for x in bd_updates]
        implanted_indicators = [x[2] for x in bd_updates]
        return ordered_updates, implanted_indicators

    # ------------------------------------------------------------------
    # Component 5: Decoy Model Crafting
    # ------------------------------------------------------------------

    def _design_decoy_models(
        self,
        k_eff: int,
        global_state_dict: Dict[str, torch.Tensor],
        backdoor_update: Dict[str, torch.Tensor],
        benign_update: Dict[str, torch.Tensor],
        benign_model: nn.Module,
        last_layer_name: str,
        ind_layer: str,
        decoy_indicator_coords: List[Tuple[int, ...]],
        normalization,
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[Tuple[Tuple[int, ...], float]]]:
        if k_eff <= 0:
            return [], []

        w_key = f"{last_layer_name}.weight"
        update_diff = (backdoor_update[w_key] - benign_update[w_key]).detach().abs().cpu().numpy()
        flat_order = np.argsort(update_diff.flatten())[:k_eff]
        decoy_coords = [np.unravel_index(int(idx), update_diff.shape) for idx in flat_order]

        benign_w_ref = benign_model.state_dict()[w_key].detach().to(self.device)
        param_threshold = float(self.atk_config.decoy_param_threshold)
        ind_scale = float(self.atk_config.indicator_scale)
        is_mnist = "MNIST" in str(self.client_config.dataset).upper()
        zero_fallback = 1e-2 if is_mnist else 1e-3

        decoy_updates: List[Dict[str, torch.Tensor]] = []
        decoy_indicators: List[Tuple[Tuple[int, ...], float]] = []

        benign_model.eval()
        for i in range(k_eff):
            decoy_model = copy.deepcopy(self.model).to(self.device)
            decoy_model.load_state_dict(global_state_dict)
            decoy_model.train()
            decoy_opt = instantiate(self.client_config.optimizer, params=decoy_model.parameters())

            r_idx, c_idx = int(decoy_coords[i][0]), int(decoy_coords[i][1])
            decoy_w_param = dict(decoy_model.named_parameters())[w_key]

            for _ in range(self.client_config.local_epochs):
                for images, labels in self.train_loader:
                    if len(labels) <= 1:
                        continue
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    if normalization:
                        images = normalization(images)

                    decoy_opt.zero_grad()
                    acc_loss = self.criterion(decoy_model(images), labels)
                    param_diff = torch.abs(decoy_w_param[r_idx, c_idx] - benign_w_ref[r_idx, c_idx])
                    if param_diff.item() > param_threshold:
                        param_loss = 1e-10 * param_diff
                    else:
                        param_loss = -10.0 * param_diff

                    loss = 0.5 * (param_loss + acc_loss)
                    loss.backward()
                    decoy_opt.step()

            dec_upd = self.weight_diff_dict(decoy_model.state_dict(), global_state_dict)
            coord = decoy_indicator_coords[i]
            dec_upd[ind_layer][coord] = dec_upd[ind_layer][coord] * ind_scale
            if dec_upd[ind_layer][coord].item() == 0.0:
                dec_upd[ind_layer][coord] = dec_upd[ind_layer][coord] + zero_fallback
            ind_val = float(dec_upd[ind_layer][coord].item())

            decoy_updates.append(dec_upd)
            decoy_indicators.append((coord, ind_val))

        return decoy_updates, decoy_indicators

    # ------------------------------------------------------------------
    # Main BackFed Client Entrypoint
    # ------------------------------------------------------------------

    def train(self, train_package: Dict[str, Any]) -> Tuple[int, ModelUpdate, Metrics]:
        self._check_required_keys(
            train_package,
            required_keys=["global_state_dict", "selected_malicious_clients", "server_round"],
        )

        global_state_dict = train_package["global_state_dict"]
        selected_malicious_clients: List[int] = train_package["selected_malicious_clients"]
        server_round: int = train_package["server_round"]
        normalization = train_package.get("normalization", None)

        assert self.client_id in selected_malicious_clients, "Client is not selected for poisoning"

        # Synchronize dynamic trigger poison module first if applicable (e.g., A3FL/IBA)
        self.model.load_state_dict(global_state_dict)
        if self.poison_module.sync_poison:
            self._update_and_sync_poison(selected_malicious_clients, server_round, normalization)

        leader_id = selected_malicious_clients[0]

        if self.client_id == leader_id:
            ind_layer = self._get_indicator_layer_name(self.model)
            last_layer_name = get_last_layer_name(self.model)
            total_adv = len(selected_malicious_clients)

            # Load or initialize persistent 3DFed state across rounds
            state = self._get_persistent_state()
            if state is None or server_round <= state.get("last_round", -1):
                k = 0
                weak_dp = False
                eff_g = min(int(self.atk_config.adv_group_size), total_adv)
                num_groups = math.ceil(total_adv / max(1, eff_g))
                alpha = [random.uniform(float(self.atk_config.noise_mask_alpha), 1.0) for _ in range(num_groups)]
            else:
                k = int(state["k"])
                weak_dp = bool(state["weak_dp"])
                alpha = list(state["alpha"])
                prev_ind_weight = state["last_global_ind_weight"]
                prev_indicators = state["indicators"]
                prev_num_bd = int(state["prev_num_bd"])
                prev_group_size = int(state["prev_group_size"])

                global_ind_delta = global_state_dict[ind_layer].detach().cpu() - prev_ind_weight
                accept, weak_dp = self._read_indicator(global_ind_delta, prev_indicators, weak_dp)

                # Determine target group count after k update
                max_decoys = int(total_adv * float(self.atk_config.max_decoy_ratio)) if total_adv > 1 else 0
                provisional_k_eff = min(k, max_decoys)
                provisional_num_bd = max(1, total_adv - provisional_k_eff)
                target_groups = math.ceil(
                    provisional_num_bd / max(1, min(int(self.atk_config.adv_group_size), provisional_num_bd))
                )
                alpha, k = self._adaptive_tuning(
                    accept=accept,
                    alpha=alpha,
                    k=k,
                    weak_dp=weak_dp,
                    prev_num_bd=prev_num_bd,
                    prev_group_size=prev_group_size,
                    target_num_groups=target_groups,
                )

            # Cap effective decoy count so at least 1 adversary sends a backdoor model
            max_decoys = int(total_adv * float(self.atk_config.max_decoy_ratio)) if total_adv > 1 else 0
            k_eff = min(k, max_decoys)
            num_bd = total_adv - k_eff
            eff_group_size = min(int(self.atk_config.adv_group_size), num_bd)
            target_groups = math.ceil(num_bd / max(1, eff_group_size))
            while len(alpha) < target_groups:
                alpha.append(random.uniform(float(self.atk_config.noise_mask_alpha), 1.0))
            alpha = alpha[:target_groups]

            log(
                INFO,
                f"3DFed [round {server_round}] leader={leader_id} | total_adv={total_adv}, "
                f"backdoor_adv={num_bd}, decoy_adv={k_eff} (k={k}), alpha={[round(a, 3) for a in alpha]}, weakDP={weak_dp}",
            )

            # 1. Benign reference training
            benign_model, benign_update = self._benign_reference_training(global_state_dict, normalization)
            benign_norm = self._compute_update_norm(benign_update)

            # 2. Constrained backdoor training + norm alignment scaling
            backdoor_update, training_metrics = self._constrained_backdoor_training(
                global_state_dict, normalization
            )
            backdoor_norm = self._compute_update_norm(backdoor_update)
            weight_scale = float(self.atk_config.weight_scale)
            scale_f = min(benign_norm / (backdoor_norm + 1e-12), weight_scale)
            effective_scale = max(scale_f, 1.0)
            log(
                INFO,
                f"3DFed: benign_norm={benign_norm:.4f}, backdoor_norm={backdoor_norm:.4f}, "
                f"effective_scale={effective_scale:.4f}",
            )
            self._scale_update_inplace(backdoor_update, effective_scale)

            # 3. Indicator design
            indicator_coords = self._design_indicator(
                total_devices=total_adv,
                global_state_dict=global_state_dict,
                backdoor_update=backdoor_update,
                benign_update=benign_update,
                ind_layer=ind_layer,
                normalization=normalization,
            )

            # 4. Noise mask optimization + indicator implantation for backdoor adversaries
            bd_updates, bd_indicators = self._design_noise_masks(
                num_bd=num_bd,
                backdoor_update=backdoor_update,
                last_layer_name=last_layer_name,
                ind_layer=ind_layer,
                alpha=alpha,
                indicator_coords=indicator_coords[:num_bd],
                weak_dp=weak_dp,
            )

            # 5. Decoy model crafting + indicator implantation (if k_eff > 0)
            decoy_updates, decoy_indicators = self._design_decoy_models(
                k_eff=k_eff,
                global_state_dict=global_state_dict,
                backdoor_update=backdoor_update,
                benign_update=benign_update,
                benign_model=benign_model,
                last_layer_name=last_layer_name,
                ind_layer=ind_layer,
                decoy_indicator_coords=indicator_coords[num_bd:],
                normalization=normalization,
            )

            all_updates = bd_updates + decoy_updates
            all_indicators = bd_indicators + decoy_indicators

            # Persist state for next round's indicator feedback
            self._set_persistent_state(
                {
                    "last_round": server_round,
                    "last_global_ind_weight": global_state_dict[ind_layer].detach().cpu().clone(),
                    "indicators": all_indicators,
                    "alpha": alpha,
                    "k": k,
                    "weak_dp": weak_dp,
                    "prev_num_bd": num_bd,
                    "prev_group_size": eff_group_size,
                }
            )

            # Move updates to CPU for clean Ray serialization & distribute to all selected malicious clients
            per_client_updates = {
                cid: {name: tensor.detach().cpu() for name, tensor in upd.items()}
                for cid, upd in zip(selected_malicious_clients, all_updates)
            }
            round_package = {
                "updates": per_client_updates,
                "metrics": training_metrics,
            }
            self._post_round_package(server_round, round_package)
        else:
            round_package = self._wait_round_package(server_round)

        client_update = {
            name: tensor.to(self.device)
            for name, tensor in round_package["updates"][self.client_id].items()
        }
        training_metrics = round_package["metrics"]
        return len(self.train_dataset), client_update, training_metrics
