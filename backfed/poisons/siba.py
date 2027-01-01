"""
SIBA (Sparse and Invisible Backdoor Attack) poison module for BackFed.

Paper: "Backdoor Attack with Sparse and Invisible Trigger" (IEEE TIFS 2024)
Reference: https://github.com/YinghuaGao/SIBA

Core mechanisms faithfully adapted from official `optimize_siba.py` to BackFed's FL Poison interface:
  1. Uses the current FL global model directly as the surrogate model for trigger optimization.
  2. Clamped cross-entropy loss: mean(min(CE(model(x + delta), y_target), beta)) to prevent outlier
     samples from dominating universal perturbation gradients.
  3. Alternating L0 + L_inf optimization:
       - Every `epoch_step` epochs, ranks spatial pixels by mean absolute gradient summed across RGB
         channels and builds a binary mask with at most `k` active pixels (L0 <= k).
       - Updates the universal perturbation `uap` via sign gradient descent with step `eps * step_decay`,
         applies `mask`, and clamps within `[-eps, eps]` (L_inf <= epsilon / 255).
  4. Retains the optimal `(uap, mask)` achieving minimum clamped loss, and synchronizes across
     malicious clients via ContextActor (`sync_poison = True`).
"""

import os
import time
from logging import INFO, WARNING

import torch
import torch.nn as nn
from omegaconf import DictConfig

from backfed.const import IMG_SIZE
from backfed.utils import log
from .base import Poison


DEFAULT_PARAMS = {
    "epsilon": 8.0,          # L_inf bound in [0, 255] pixel scale (official optimize_siba.py: 8.0)
    "k": 100,                # L0 sparsity budget: max number of perturbed pixels (official CIFAR-10: 100)
    "beta": 10.0,            # Clamped CE threshold (official optimize_siba.py: 10.0)
    "step_decay": 0.8,       # Step size multiplier: eps_step = (epsilon/255) * step_decay
    "epoch_step": 5,         # Recompute Top-k spatial mask every `epoch_step` epochs
    "outter_epochs": 100,    # Max optimization epochs per poison_update (early stops at threshold_asr)
    "threshold_asr": 0.85,   # Early stopping ASR threshold on local data
    "optimize_once": True,   # Official SIBA: optimize (uap, mask) once on converged global model and reuse
    "save_trigger_at_last": False,
}


class SIBA(Poison):
    """SIBA (IEEE TIFS 2024) sparse and invisible universal trigger poison module."""

    def __init__(self, params: DictConfig, client_id: int = -1, **kwargs) -> None:
        super().__init__(params, client_id, sync_poison=True)

        params_to_update = DEFAULT_PARAMS.copy()
        params_to_update.update(kwargs)
        for key, value in params_to_update.items():
            setattr(self, key, value)

        dataset_key = str(self.params.dataset).upper()
        img_h, img_w, img_c = IMG_SIZE.get(dataset_key, (32, 32, 3))
        self.img_shape = (img_c, img_h, img_w)

        self.uap = torch.zeros(self.img_shape, dtype=torch.float32, device=self.device)
        self.mask = torch.zeros((1, img_h, img_w), dtype=torch.float32, device=self.device)
        self.initialized = False

        if self.save_trigger_at_last:
            self.trigger_path = os.path.join("backfed/poisons/saved", "siba")
            os.makedirs(self.trigger_path, exist_ok=True)

    def set_device(self, device: torch.device):
        super().set_device(device)
        self.uap = self.uap.to(device)
        self.mask = self.mask.to(device)

    @torch.no_grad()
    def poison_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply sparse & invisible trigger: clamp(inputs + uap * mask, 0, 1)."""
        if inputs.numel() == 0:
            return inputs
        trigger = (self.uap * self.mask).to(device=inputs.device, dtype=inputs.dtype)
        return torch.clamp(inputs + trigger.unsqueeze(0), min=0.0, max=1.0)

    def poison_update(self, client_id, server_round, initial_model, dataloader, normalization=None, **kwargs):
        """Optimize SIBA sparse (L0 <= k) and invisible (L_inf <= eps) trigger on initial_model."""
        if self.optimize_once and self.initialized:
            return

        log(
            INFO,
            f"Client [{client_id}]: Optimize SIBA trigger at round {server_round} "
            f"(k={self.k}, epsilon={self.epsilon}/255, beta={self.beta}, target_class={self.params.target_class})",
        )
        start_time = time.time()

        if len(dataloader) == 0:
            log(WARNING, f"Client [{client_id}]: Empty dataloader, skipping SIBA optimization")
            return

        initial_model.eval()
        for p in initial_model.parameters():
            p.requires_grad = False

        eps = float(self.epsilon) / 255.0
        eps_step = eps * float(self.step_decay)
        k_pixels = min(int(self.k), self.img_shape[1] * self.img_shape[2])
        epoch_step = max(1, int(self.epoch_step))
        beta_tensor = torch.tensor(float(self.beta), dtype=torch.float32, device=self.device)
        ce_none = nn.CrossEntropyLoss(reduction="none")

        delta = self.uap.detach().clone().to(self.device)
        mask = self.mask.detach().clone().to(self.device)

        best_loss = float("inf")
        best_uap = delta.clone()
        best_mask = mask.clone()
        local_asr = 0.0
        threshold_asr = float(self.threshold_asr)

        for epoch in range(int(self.outter_epochs)):
            if self.initialized and local_asr >= threshold_asr:
                log(
                    INFO,
                    f"Client [{client_id}]: SIBA early stop at epoch {epoch} "
                    f"(local_asr={local_asr * 100:.2f}% >= {threshold_asr * 100:.2f}%)",
                )
                break

            epoch_loss = 0.0
            bd_correct = 0
            total_samples = 0

            for batch_idx, (x_val, y_val) in enumerate(dataloader):
                if len(y_val) <= 1:
                    continue
                x_val = x_val.to(self.device)
                y_val = y_val.to(self.device)
                y_target = self.poison_labels(y_val)

                # Differentiable universal perturbation replicated across batch (exact optimize_siba.py flow)
                batch_delta = delta.unsqueeze(0).expand(x_val.shape[0], -1, -1, -1).clone().detach().requires_grad_(True)
                perturbed = torch.clamp(x_val + batch_delta, min=0.0, max=1.0)
                model_in = normalization(perturbed) if normalization else perturbed

                outputs = initial_model(model_in)
                loss = torch.mean(torch.minimum(ce_none(outputs, y_target), beta_tensor))
                loss.backward()

                mean_grad = batch_delta.grad.detach().mean(dim=0)

                # Periodically update Top-k spatial mask based on gradient magnitude across channels
                if (batch_idx == 0 and epoch % epoch_step == 0) or mask.sum().item() == 0:
                    z = mean_grad.abs().sum(dim=0).reshape(-1)
                    _, top_idx = torch.topk(z, k=k_pixels, largest=True)
                    new_mask = torch.zeros(self.img_shape[1] * self.img_shape[2], device=self.device)
                    new_mask[top_idx] = 1.0
                    mask = new_mask.view(1, self.img_shape[1], self.img_shape[2])

                # Signed gradient descent masked to Top-k pixels & clamped to [-eps, eps]
                delta = (delta - mean_grad.sign() * eps_step) * mask
                delta = torch.clamp(delta, min=-eps, max=eps)

                epoch_loss += loss.item()
                bd_correct += (outputs.argmax(dim=1) == y_target).sum().item()
                total_samples += len(y_target)

            avg_loss = epoch_loss / max(1, len(dataloader))
            if total_samples > 0:
                local_asr = bd_correct / total_samples

            if avg_loss < best_loss:
                best_loss = avg_loss
                best_uap = delta.detach().clone()
                best_mask = mask.detach().clone()

            if epoch % 10 == 0:
                log(
                    INFO,
                    f"SIBA epoch {epoch}: local_asr={local_asr * 100:.2f}% | "
                    f"clamped_loss={avg_loss:.4f} | active_pixels={int(mask.sum().item())}",
                )

            # Allow early stopping even on first round once threshold_asr is hit
            if local_asr >= threshold_asr:
                best_uap = delta.detach().clone()
                best_mask = mask.detach().clone()
                log(
                    INFO,
                    f"Client [{client_id}]: SIBA reached threshold ASR at epoch {epoch} "
                    f"({local_asr * 100:.2f}% >= {threshold_asr * 100:.2f}%)",
                )
                break

        self.uap = best_uap
        self.mask = best_mask
        self.initialized = True

        for p in initial_model.parameters():
            p.requires_grad = True

        log(
            INFO,
            f"Client [{client_id}]: SIBA trigger optimized in {time.time() - start_time:.2f}s "
            f"(best_loss={best_loss:.4f}, final_asr={local_asr * 100:.2f}%, L0={int(self.mask.sum().item())}, "
            f"L_inf={self.uap.abs().max().item() * 255:.2f}/255)",
        )

    def get_shared_resources(self) -> dict:
        return {
            "uap": self.uap.detach().clone().cpu(),
            "mask": self.mask.detach().clone().cpu(),
            "initialized": self.initialized,
        }

    def update_shared_resources(self, resources: dict):
        self.uap = resources["uap"].to(self.device)
        self.mask = resources["mask"].to(self.device)
        self.initialized = bool(resources.get("initialized", True))

    def poison_finish(self):
        if self.save_trigger_at_last:
            torch.save(
                {"uap": self.uap.detach().cpu(), "mask": self.mask.detach().cpu()},
                os.path.join(self.trigger_path, "siba_trigger_latest.pt"),
            )
