"""
WaveAttack poison module for BackFed.

Paper: "WaveAttack: Asymmetric Frequency Obfuscation-based Backdoor Attacks Against Deep Neural Networks" (NeurIPS 2024)
Reference: https://github.com/BililiCode/Waveattack-NeurIPS-2024

Core mechanisms faithfully adapted to BackFed's Poison interface:
  1. Pure-PyTorch 1-level 2D orthogonal Haar DWT / IDWT operating on the diagonal high-frequency subband (HH).
  2. UNet-based sample-specific trigger generator on the HH subband with L1 residual regularization.
  3. Asymmetric frequency obfuscation: lower residual scale during training (lambda_1) vs. amplified scale
     during inference/evaluation (lambda_2).
  4. Cross-mode negative samples during local training (triggered inputs retaining original clean labels)
     to break latent-space separability between clean and backdoor representations.
  5. Cross-client synchronization via ContextActor (`sync_poison = True`).
"""

import os
import time
from logging import INFO, WARNING
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from backfed.const import IMG_SIZE
from backfed.utils import log
from .base import Poison


DEFAULT_PARAMS = {
    "atk_lr": 1e-3,
    "outter_epochs": 100,
    "threshold_asr": 0.85,
    "lambda_1": 0.05,      # Training-time HH residual scale (imperceptible in pixel space)
    "lambda_2": 0.15,      # Eval-time asymmetric HH residual scale (3x amplified at inference)
    "l1_weight": 1.0,      # L1 residual sparsity weight in generator loss (official train.py: 1.0)
    "cross_ratio": 0.05,   # Fraction of cross-mode samples per batch (official config.py p_cross: 0.05)
    "save_atk_model_at_last": False,
}


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class WaveUNet(nn.Module):
    """
    Official WaveAttack UNet trigger generator (networks/UNet.py), using size-matched
    nearest-neighbor upsampling so it works cleanly on any HH subband resolution (e.g. 14x14, 16x16, 32x32).
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3) -> None:
        super().__init__()
        self.dconv_down1 = _double_conv(in_channels, 64)
        self.dconv_down2 = _double_conv(64, 128)
        self.dconv_down3 = _double_conv(128, 256)
        self.dconv_down4 = _double_conv(256, 512)

        self.pool = nn.AvgPool2d(2)

        self.dconv_up3 = _double_conv(256 + 512, 256)
        self.dconv_up2 = _double_conv(128 + 256, 128)
        self.dconv_up1 = _double_conv(128 + 64, 64)

        self.conv_last = nn.Sequential(
            nn.Conv2d(64, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
        )
        self.act = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv1 = self.dconv_down1(x)
        x = self.pool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.pool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.pool(conv3)

        x = self.dconv_down4(x)

        x = F.interpolate(x, size=conv3.shape[-2:], mode="nearest")
        x = self.dconv_up3(torch.cat([x, conv3], dim=1))

        x = F.interpolate(x, size=conv2.shape[-2:], mode="nearest")
        x = self.dconv_up2(torch.cat([x, conv2], dim=1))

        x = F.interpolate(x, size=conv1.shape[-2:], mode="nearest")
        x = self.dconv_up1(torch.cat([x, conv1], dim=1))

        return self.act(self.conv_last(x))


def haar_dwt2d(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """
    1-level orthogonal 2D Haar DWT matching pytorch_wavelets DWTForward(J=1, wave='haar', mode='zero').
    Returns (LL, LH, HL, HH, (orig_h, orig_w)).
    """
    orig_h, orig_w = x.shape[-2], x.shape[-1]
    pad_h = orig_h % 2
    pad_w = orig_w % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)

    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]

    ll = (x00 + x01 + x10 + x11) * 0.5
    lh = (x00 + x01 - x10 - x11) * 0.5
    hl = (x00 - x01 + x10 - x11) * 0.5
    hh = (x00 - x01 - x10 + x11) * 0.5
    return ll, lh, hl, hh, (orig_h, orig_w)


def haar_idwt2d(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
    orig_hw: Tuple[int, int],
) -> torch.Tensor:
    """Exact inverse of haar_dwt2d."""
    b, c, h2, w2 = ll.shape
    out = ll.new_empty((b, c, h2 * 2, w2 * 2))
    out[:, :, 0::2, 0::2] = (ll + lh + hl + hh) * 0.5
    out[:, :, 0::2, 1::2] = (ll + lh - hl - hh) * 0.5
    out[:, :, 1::2, 0::2] = (ll - lh + hl - hh) * 0.5
    out[:, :, 1::2, 1::2] = (ll - lh - hl + hh) * 0.5
    return out[:, :, : orig_hw[0], : orig_hw[1]]


class WaveAttack(Poison):
    """WaveAttack (NeurIPS 2024) asymmetric wavelet-domain backdoor poison module."""

    def __init__(self, params: DictConfig, client_id: int = -1, **kwargs) -> None:
        super().__init__(params, client_id, sync_poison=True)

        params_to_update = DEFAULT_PARAMS.copy()
        params_to_update.update(kwargs)
        for key, value in params_to_update.items():
            setattr(self, key, value)

        dataset_key = str(self.params.dataset).upper()
        _, _, num_channels = IMG_SIZE.get(dataset_key, (32, 32, 3))
        self.num_channels = num_channels

        self.atk_model = WaveUNet(in_channels=num_channels, out_channels=num_channels).to(self.device)
        self.atk_model_name = "waveattack_unet"

        if self.save_atk_model_at_last:
            self.atk_model_path = os.path.join("backfed/poisons/saved", "waveattack")
            os.makedirs(self.atk_model_path, exist_ok=True)

    def set_device(self, device: torch.device):
        super().set_device(device)
        self.atk_model = self.atk_model.to(device)

    def _apply_wave_trigger(
        self, inputs: torch.Tensor, eval_mode: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inject UNet-generated residual into the Haar HH subband and reconstruct."""
        if inputs.numel() == 0:
            return inputs, inputs.new_zeros((0,))

        orig_dtype = inputs.dtype
        x = inputs.to(self.device, dtype=torch.float32)
        ll, lh, hl, hh, orig_hw = haar_dwt2d(x)

        scale = float(self.lambda_2) if eval_mode else float(self.lambda_1)
        residual = self.atk_model(hh) * scale
        encoded_hh = hh + residual

        bd_inputs = haar_idwt2d(ll, lh, hl, encoded_hh, orig_hw).clamp(0.0, 1.0)
        return bd_inputs.to(dtype=orig_dtype), residual

    @torch.no_grad()
    def poison_inputs(self, inputs: torch.Tensor, eval_mode: bool = False) -> torch.Tensor:
        """Apply WaveAttack trigger to inputs (defaults to training scale lambda_1)."""
        was_training = self.atk_model.training
        self.atk_model.eval()
        bd_inputs, _ = self._apply_wave_trigger(inputs, eval_mode=eval_mode)
        if was_training:
            self.atk_model.train()
        return bd_inputs

    def poison_batch(self, batch, mode: str = "train"):
        """
        Apply WaveAttack poisoning to a batch:
          - mode == "train": poisons `poison_ratio` samples with target labels (lambda_1),
            plus `cross_ratio` cross-mode samples with trigger (lambda_1) & original clean labels.
          - mode == "test": applies asymmetric amplified trigger (lambda_2) on filtered test samples.
        """
        poison_inputs, poison_labels = batch
        poison_inputs = poison_inputs.to(self.device, non_blocking=True).clone()
        poison_labels = poison_labels.to(self.device, non_blocking=True).clone()

        if mode == "train":
            bs = len(poison_labels)
            num_bd = int(self.params.poison_ratio * bs)
            num_cross = min(int(float(self.cross_ratio) * bs), max(0, bs - num_bd))

            if num_bd > 0:
                if self.params.attack_type == "one2one":
                    bd_mask = torch.zeros(bs, dtype=torch.bool, device=self.device)
                    bd_mask[:num_bd] = poison_labels[:num_bd] == self.params.source_class
                    if bd_mask.any():
                        poison_inputs[bd_mask] = self.poison_inputs(poison_inputs[bd_mask], eval_mode=False)
                        poison_labels[bd_mask] = self.poison_labels(poison_labels[bd_mask])
                else:
                    poison_inputs[:num_bd] = self.poison_inputs(poison_inputs[:num_bd], eval_mode=False)
                    poison_labels[:num_bd] = self.poison_labels(poison_labels[:num_bd])

            if num_cross > 0:
                cross_slice = slice(num_bd, num_bd + num_cross)
                poison_inputs[cross_slice] = self.poison_inputs(poison_inputs[cross_slice], eval_mode=False)
                # Cross-mode intentionally preserves original clean labels

            return poison_inputs, poison_labels

        elif mode == "test":
            filter_mask = self.get_filter_mask(poison_labels, mode="test")
            if filter_mask.any():
                poison_inputs[filter_mask] = self.poison_inputs(poison_inputs[filter_mask], eval_mode=True)
                poison_labels[filter_mask] = self.poison_labels(poison_labels[filter_mask])
            return poison_inputs[filter_mask], poison_labels[filter_mask]

        else:
            raise ValueError(f"Invalid mode: {mode}")

    def poison_update(self, client_id, server_round, initial_model, dataloader, normalization=None, **kwargs):
        """Train/update the WaveAttack UNet trigger generator against the current global model."""
        log(
            INFO,
            f"Client [{client_id}]: Train WaveAttack generator at round {server_round} "
            f"(lambda_1={self.lambda_1}, lambda_2={self.lambda_2}, cross_ratio={self.cross_ratio}, "
            f"target_class={self.params.target_class})",
        )
        start_time = time.time()

        if len(dataloader) == 0:
            log(WARNING, f"Client [{client_id}]: Empty dataloader, skipping WaveAttack generator update")
            return

        loss_fn = nn.CrossEntropyLoss()
        initial_model.eval()
        for p in initial_model.parameters():
            p.requires_grad = False

        self.atk_model = self.atk_model.to(self.device)
        self.atk_model.train()
        atk_optimizer = torch.optim.Adam(self.atk_model.parameters(), lr=float(self.atk_lr))

        local_asr = 0.0
        threshold_asr = float(self.threshold_asr)
        l1_weight = float(self.l1_weight)

        for epoch in range(int(self.outter_epochs)):
            if local_asr >= threshold_asr:
                log(
                    INFO,
                    f"Client [{client_id}]: WaveAttack early stop at epoch {epoch} "
                    f"(local_asr={local_asr * 100:.2f}% >= {threshold_asr * 100:.2f}%)",
                )
                break

            bd_correct = 0
            total_samples = 0
            total_ce = 0.0
            total_l1 = 0.0

            for images, labels in dataloader:
                if len(labels) <= 1:
                    continue
                images = images.to(self.device)
                labels = labels.to(self.device)

                atk_optimizer.zero_grad()
                bd_inputs, residual = self._apply_wave_trigger(images, eval_mode=False)
                bd_labels = self.poison_labels(labels)

                model_in = normalization(bd_inputs) if normalization else bd_inputs
                outputs = initial_model(model_in)
                loss_ce = loss_fn(outputs, bd_labels)
                loss_l1 = torch.abs(residual).mean()
                loss = loss_ce + l1_weight * loss_l1

                loss.backward()
                atk_optimizer.step()

                bd_correct += (outputs.argmax(dim=1) == bd_labels).sum().item()
                total_samples += len(bd_labels)
                total_ce += loss_ce.item()
                total_l1 += loss_l1.item()

            if total_samples > 0:
                local_asr = bd_correct / total_samples
                if epoch % 10 == 0:
                    log(
                        INFO,
                        f"WaveAttack epoch {epoch}: local_asr={local_asr * 100:.2f}% | "
                        f"ce_loss={total_ce / len(dataloader):.4f} | l1_res={total_l1 / len(dataloader):.6f}",
                    )

        for p in initial_model.parameters():
            p.requires_grad = True
        self.atk_model.eval()
        log(INFO, f"Client [{client_id}]: WaveAttack generator trained in {time.time() - start_time:.2f}s (ASR={local_asr * 100:.2f}%)")

    def get_shared_resources(self) -> dict:
        return {
            "atk_model_state_dict": {k: v.detach().cpu() for k, v in self.atk_model.state_dict().items()},
        }

    def update_shared_resources(self, resources: dict):
        self.atk_model.load_state_dict(resources["atk_model_state_dict"])
        self.atk_model = self.atk_model.to(self.device)

    def poison_finish(self):
        if self.save_atk_model_at_last:
            save_path = os.path.join(self.atk_model_path, f"{self.atk_model_name}_latest.pt")
            torch.save(self.atk_model.state_dict(), save_path)
