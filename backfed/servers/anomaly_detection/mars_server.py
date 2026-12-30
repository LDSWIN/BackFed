"""
MARS (Malignity-Aware Backdoor Defense in Federated Learning) server implementation.
Paper: "MARS: A Malignity-Aware Backdoor Defense in Federated Learning" (NeurIPS 2025)
Reference: https://github.com/yunming181920/MARS
"""

import math
from copy import deepcopy
from logging import INFO, WARNING
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans

from backfed.const import ModelUpdate, client_id, num_examples
from backfed.utils import log
from .anomaly_detection_server import (
    AnomalyDetectionServer,
    BenignClientsIds,
    MaliciousClientsIds,
)


class MARSServer(AnomalyDetectionServer):
    """
    MARS server that extracts Concentrated Backdoor Energy (CBE) from each
    reconstructed local model and uses Wasserstein distance-based K-Means
    clustering to detect and filter out backdoor models before FedAvg aggregation.
    """

    def __init__(
        self,
        server_config,
        server_type: str = "mars",
        u: float = 0.05,
        threshold: float = 0.03,
        num_clusters: int = 2,
        eta: float = 0.5,
        **kwargs,
    ) -> None:
        super().__init__(server_config, server_type=server_type, eta=eta, **kwargs)
        self.u = float(u)
        self.threshold = float(threshold)
        self.num_clusters = int(num_clusters)

        if not (0.0 < self.u <= 1.0):
            raise ValueError(f"MARS parameter u must be in (0, 1], got {self.u}")
        if self.num_clusters != 2:
            raise ValueError(f"MARS requires num_clusters=2, got {self.num_clusters}")

        log(
            INFO,
            f"Initialized MARS server with u={self.u}, threshold={self.threshold}, "
            f"num_clusters={self.num_clusters}, eta={self.eta}",
        )

    @torch.no_grad()
    def _reconstruct_local_model(self, client_update: ModelUpdate) -> nn.Module:
        """Reconstruct a client's local model G + Delta_i from global_model and client_update."""
        local_model = deepcopy(self.global_model)
        local_state = local_model.state_dict()
        for name, data in client_update.items():
            if any(pattern in name for pattern in self.ignore_weights):
                continue
            if name in local_state:
                local_state[name].add_(
                    data.to(device=local_state[name].device, dtype=local_state[name].dtype)
                )
        return local_model

    @torch.no_grad()
    def _compute_cbe(self, net: nn.Module) -> np.ndarray:
        """
        Compute Concentrated Backdoor Energy (CBE) for a model, following official MARS.

        For each Conv2d -> BatchNorm2d pair, computes per-channel Backdoor Energy (BE)
        as the spectral norm (largest singular value) of the BN-scaled convolution kernel,
        selects the top-u fraction of channels per layer, and concatenates them into a 1D vector.
        """
        all_lips: List[torch.Tensor] = []
        conv = None

        for _, module in net.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                if conv is None or module.weight is None or module.running_var is None:
                    continue
                if conv.weight.shape[0] != module.weight.shape[0]:
                    continue

                # Sanitize running_var: replace NaN and negative values with 0
                running_var = module.running_var.detach().float()
                running_var = torch.where(
                    torch.isnan(running_var), torch.zeros_like(running_var), running_var
                )
                running_var = torch.where(
                    running_var < 0, torch.zeros_like(running_var), running_var
                )

                std = (running_var + 1e-5).sqrt()
                scale = (module.weight.detach().float() / std).abs()

                # Batched SVD over channels: (C_out, C_in, kH * kW), numerically identical to per-channel torch.svd
                conv_w = conv.weight.detach().float()
                scaled_w = conv_w.reshape(conv_w.shape[0], conv_w.shape[1], -1) * scale.view(-1, 1, 1)
                channel_lips = torch.linalg.svdvals(scaled_w.cpu()).max(dim=-1).values

                q_threshold = torch.quantile(channel_lips, 1.0 - self.u)
                top_k_lips = channel_lips[channel_lips >= q_threshold]

                # Guard against exact-tie length mismatch across clients at the quantile boundary
                n_channels = channel_lips.numel()
                expected_k = max(1, min(n_channels, n_channels - math.ceil((n_channels - 1) * (1.0 - self.u))))
                if top_k_lips.numel() != expected_k:
                    top_indices = torch.topk(channel_lips, k=expected_k).indices
                    top_indices, _ = torch.sort(top_indices)
                    top_k_lips = channel_lips[top_indices]

                all_lips.append(top_k_lips)

            elif isinstance(module, nn.Conv2d):
                conv = module

        if not all_lips:
            return np.array([], dtype=np.float32)

        return torch.cat(all_lips).cpu().numpy()

    @staticmethod
    def _compute_wasserstein_distance_matrix(cbe_list: List[np.ndarray]) -> np.ndarray:
        """Compute symmetric pairwise 1D Wasserstein distance matrix between client CBE vectors."""
        n = len(cbe_list)
        distance_matrix = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                distance = wasserstein_distance(cbe_list[i], cbe_list[j])
                distance_matrix[i, j] = distance
                distance_matrix[j, i] = distance
        return distance_matrix

    def _cluster_and_detect(self, cbe_list: List[np.ndarray]) -> np.ndarray:
        """
        Cluster clients via K-Means (k=2) on the Wasserstein distance matrix and identify
        the malicious cluster as the one with the larger L1 norm when center distance > threshold.
        """
        distance_matrix = self._compute_wasserstein_distance_matrix(cbe_list)
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=0, n_init=10).fit(distance_matrix)
        labels = kmeans.labels_

        if len(np.unique(labels)) < self.num_clusters:
            return np.zeros_like(labels)

        clusters = [[] for _ in range(self.num_clusters)]
        for i, label in enumerate(labels):
            clusters[label].append(cbe_list[i])

        centers = [np.mean(cluster, axis=0) for cluster in clusters]
        center_distance = wasserstein_distance(centers[0], centers[1])
        log(INFO, f"MARS cluster center Wasserstein distance: {center_distance:.6f} (threshold={self.threshold})")

        if center_distance <= self.threshold:
            return np.zeros_like(labels)

        center_norms = [float(np.linalg.norm(center, ord=1)) for center in centers]
        log(INFO, f"MARS cluster center L1 norms: {[round(n, 4) for n in center_norms]}")
        anomaly_cluster = int(np.argmax(center_norms))
        return np.where(labels == anomaly_cluster, -1, 0)

    def detect_anomalies(
        self, client_updates: List[Tuple[client_id, num_examples, ModelUpdate]]
    ) -> Tuple[MaliciousClientsIds, BenignClientsIds]:
        """Detect malicious client updates using MARS (CBE + Wasserstein clustering)."""
        client_ids = [cid for cid, _, _ in client_updates]

        if len(client_updates) < self.num_clusters:
            log(WARNING, f"MARS: Only {len(client_updates)} updates received; treating all as benign.")
            return [], client_ids

        cbe_list: List[np.ndarray] = []
        for _, _, client_update in client_updates:
            local_model = self._reconstruct_local_model(client_update)
            cbe = self._compute_cbe(local_model)
            if cbe.size == 0:
                log(WARNING, "MARS: Model has no Conv2d+BatchNorm2d pairs for CBE; treating all as benign.")
                return [], client_ids
            cbe_list.append(cbe)

        anomaly_labels = self._cluster_and_detect(cbe_list)
        malicious_clients = [cid for cid, label in zip(client_ids, anomaly_labels) if label == -1]
        benign_clients = [cid for cid, label in zip(client_ids, anomaly_labels) if label == 0]
        return malicious_clients, benign_clients
