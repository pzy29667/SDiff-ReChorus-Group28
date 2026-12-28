"""ReChorus runner with per-user spectral reconstruction and sampled ranking."""
import numpy as np
import torch
from helpers.BaseRunner import BaseRunner


class SDiffRunner(BaseRunner):
    def fit(self, dataset, epoch=-1):
        model = dataset.model
        model.train()
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        clean = model.project()
        masked = model.project(mask=True)
        users = torch.as_tensor(dataset.data["user_id"], device=model.device)
        order = users[torch.randperm(len(users), device=model.device)]
        total = 0.0
        for batch in order.split(self.batch_size):
            model.optimizer.zero_grad(set_to_none=True)
            prediction = model({"clean": clean[batch], "condition": masked[batch]})
            loss = model.loss(prediction)
            loss.backward()
            model.optimizer.step()
            total += loss.detach().item() * len(batch)
        return total / len(users)

    @torch.no_grad()
    def predict(self, dataset, save_prediction=False):
        model = dataset.model
        model.eval()
        clean = model.project()
        generator = torch.Generator(device=model.device).manual_seed(model.sample_seed)
        users, inverse = np.unique(dataset.data["user_id"], return_inverse=True)
        scores = np.empty(dataset.candidates.shape, dtype=np.float32)
        # A user's rows share a single sample. Only gather supplied candidate scores.
        for first in range(0, len(users), self.eval_batch_size):
            last = first + self.eval_batch_size
            batch = torch.as_tensor(users[first:last], device=model.device)
            estimate = model.sample(clean[batch], generator)
            full = estimate @ model.basis.T
            rows = np.flatnonzero((inverse >= first) & (inverse < last))
            scores[rows] = full.cpu().numpy()[inverse[rows, None] - first, dataset.candidates[rows]]
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite model scores")
        return scores

