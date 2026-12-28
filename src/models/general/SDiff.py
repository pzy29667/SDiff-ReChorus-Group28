"""S-Diff for ReChorus General Recommendation (Xia et al., WSDM 2025)."""
import logging
import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import GeneralModel


def graph_basis(interactions, k):
    """Lowest frequencies of I - Y.T @ Y without forming a dense item graph."""
    if not 1 <= k < interactions.shape[1]:
        raise ValueError("spectral_dim must be positive and below the item count")
    user_deg = np.maximum(1, interactions.sum(axis=1).A1)
    item_deg = np.maximum(1, interactions.sum(axis=0).A1)
    normalized = (sp.diags(user_deg ** -0.5) @ interactions @ sp.diags(item_deg ** -0.5)).tocsr()
    size = interactions.shape[1]
    adjacency = LinearOperator((size, size), dtype=np.float64,
                               matvec=lambda x: normalized.T @ (normalized @ x))
    start = np.random.default_rng(0).normal(size=size)
    with threadpool_limits(limits=1, user_api="blas"):
        values, basis = eigsh(adjacency, k=k, which="LA", v0=start, tol=1e-7)
    order = values.argsort()[::-1]
    basis = basis[:, order]
    # Pick a deterministic sign for each eigenvector.
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(k)])
    frequencies = np.clip(1 - values[order], 0, 1)
    logging.info("Frequency range %.8f to %.8f", frequencies.min(), frequencies.max())
    return torch.tensor(basis, dtype=torch.float32), torch.tensor(frequencies, dtype=torch.float32)


class Denoiser(nn.Module):
    def __init__(self, k, width):
        super().__init__()
        self.modulation = nn.Linear(k, 2 * k)
        self.register_buffer("rates", torch.exp(-math.log(10000) * torch.arange(16) / 16))
        self.mlp = nn.Sequential(nn.Linear(k + 32, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, k))

    def forward(self, noisy, condition, t):
        scale, shift = self.modulation(condition).chunk(2, dim=1)
        fused = noisy + (1 + scale) * condition + shift
        angles = t * self.rates * 1000
        return self.mlp(torch.cat([fused, angles.sin(), angles.cos()], dim=1))


class SDiff(GeneralModel):
    runner = "SDiffRunner"
    extra_log_args = ["spectral_dim", "steps", "schedule", "sigma_max", "alpha_min", "width"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--spectral_dim", type=int, default=200)
        parser.add_argument("--steps", type=int, default=5)
        parser.add_argument("--width", type=int, default=256)
        parser.add_argument("--sigma_max", type=float, default=0.5)
        parser.add_argument("--alpha_min", type=float, default=0.05)
        parser.add_argument("--schedule", choices=["spectral", "uniform"], default="spectral")
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.steps = args.steps
        self.schedule = args.schedule
        self.alpha_min = args.alpha_min
        self.sigma_max = args.sigma_max
        self.sample_seed = args.random_seed + 10000
        if self.steps < 1 or not 0 <= self.alpha_min <= 1 or not 0 < self.sigma_max <= 1:
            raise ValueError("Invalid step count or schedule bounds")
        train = corpus.data_df["train"]
        history = sp.csr_matrix((np.ones(len(train)), (train.user_id, train.item_id)),
                                shape=(self.user_num, self.item_num))
        history.data.fill(1)
        self.users = np.flatnonzero(np.diff(history.indptr))
        if getattr(args, "load", 0) and not args.train:
            # The checkpoint includes both buffers. A full eigen-solve is unnecessary for reload.
            basis = torch.zeros(self.item_num, args.spectral_dim)
            frequencies = torch.zeros(args.spectral_dim)
        else:
            basis, frequencies = graph_basis(history, args.spectral_dim)
        self.register_buffer("basis", basis)
        self.register_buffer("frequencies", frequencies)
        self.register_buffer("indices", torch.LongTensor(history.indices), persistent=False)
        self.register_buffer("offsets", torch.LongTensor(history.indptr), persistent=False)
        self.denoise = Denoiser(args.spectral_dim, args.width)
        self.register_buffer("_clean", None, persistent=False)
        self.register_load_state_dict_post_hook(self.clear_projection)

    @staticmethod
    def clear_projection(module, incompatible_keys):
        module._clean = None

    def project(self, mask=False):
        # Sum the retained items' spectral rows, equivalent to Mask(X) @ U.
        if not mask and self._clean is not None:
            return self._clean
        weights = None
        if mask:
            weights = (torch.rand(self.indices.shape, device=self.device) < 0.5).float()
        projected = F.embedding_bag(self.indices, self.basis, self.offsets, mode="sum",
                                    per_sample_weights=weights, include_last_offset=True)
        if not mask:
            self._clean = projected
        return projected

    def coefficients(self, t):
        decay = torch.exp(-t * self.frequencies)
        alpha = self.alpha_min + (1 - self.alpha_min) * decay
        sigma = (1 - decay.square()).clamp_min(0).sqrt().clamp_max(self.sigma_max)
        if self.schedule == "uniform":
            # Equalize frequencies while matching the mean squared coefficients.
            alpha = alpha.square().mean(dim=1, keepdim=True).sqrt()
            sigma = sigma.square().mean(dim=1, keepdim=True).sqrt()
        return alpha, sigma

    def forward(self, feed_dict):
        clean = feed_dict["clean"]
        condition = feed_dict["condition"]
        t = torch.rand((len(clean), 1), device=clean.device)
        condition = condition * (torch.rand_like(t) >= 0.02)
        alpha, sigma = self.coefficients(t)
        noisy = clean * alpha + sigma * torch.randn_like(clean)
        estimate = self.denoise(noisy, condition, t)
        return {"estimate": estimate, "clean": clean}

    def loss(self, out_dict):
        return F.mse_loss(out_dict["estimate"], out_dict["clean"])

    @torch.no_grad()
    def sample(self, condition, generator):
        def noise():
            return torch.randn(condition.shape, device=condition.device, generator=generator)

        t = torch.ones((len(condition), 1), device=condition.device)
        alpha, sigma = self.coefficients(t)
        noisy = alpha * condition + sigma * noise()
        for step in range(self.steps, 0, -1):
            t.fill_(step / self.steps)
            guided = self.denoise(noisy, condition, t)
            uncond = self.denoise(noisy, torch.zeros_like(condition), t)
            estimate = 0.98 * guided + 0.02 * uncond
            if step > 1:
                alpha, sigma = self.coefficients(t - 1 / self.steps)
                noisy = alpha * estimate + sigma * noise()
        return estimate

    class Dataset(GeneralModel.Dataset):
        def __init__(self, model, corpus, phase):
            if phase == "train":
                self.model, self.corpus, self.phase = model, corpus, phase
                self.data = {"user_id": model.users}
            else:
                super().__init__(model, corpus, phase)

        def prepare(self):
            if self.phase == "train":
                return
            if self.model.test_all:
                raise ValueError("These experiments use fixed sampled candidates (test_all=0).")
            self.candidates = np.column_stack([self.data["item_id"], self.data["neg_items"]])
            self.model.buffer = 0

        def actions_before_epoch(self):
            pass

        def _get_feed_dict(self, index):
            if self.phase == "train":
                return {"user_id": self.data["user_id"][index]}
            return super()._get_feed_dict(index)

