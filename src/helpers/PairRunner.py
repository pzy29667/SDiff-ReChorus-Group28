"""Batched CPU training for two ReChorus baselines on the fixed A splits."""
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader
from helpers.BaseRunner import BaseRunner


class PairRunner(BaseRunner):
    def _pairs(self, ds):
        if not hasattr(self, 'mask'):
            df = ds.corpus.data_df['train']
            self.users = df.user_id.to_numpy(dtype=np.int64, copy=True)
            self.targets = df.item_id.to_numpy(dtype=np.int64, copy=True)
            self.mask = np.zeros((ds.corpus.n_users, ds.corpus.n_items), dtype=bool)
            self.mask[self.users, self.targets] = True
            if self.mask[:, 1:].all(axis=1).any():
                raise ValueError('User has no available training negatives')
        neg = np.random.randint(1, ds.corpus.n_items, size=len(self.users))
        bad = np.flatnonzero(self.mask[self.users, neg])
        while bad.size:
            neg[bad] = np.random.randint(1, ds.corpus.n_items, size=len(bad))
            bad = bad[self.mask[self.users[bad], neg[bad]]]
        return torch.from_numpy(np.column_stack((self.users, self.targets, neg)))

    def fit(self, dataset, epoch=-1):
        model = dataset.model
        assert model.device.type == 'cpu' and model.num_neg == 1 and self.optimizer_name == 'Adam'
        if model.optimizer is None:
            logging.info('CPU fused Adam, batched rejection sampling, one training negative')
            model.optimizer = torch.optim.Adam(model.customize_parameters(),
                lr=self.learning_rate, weight_decay=self.l2, fused=True)
        pairs = self._pairs(dataset)
        model.train()
        losses = []
        # Same shuffled index stream as the single-worker DataLoader, gathered by batch.
        batches = DataLoader(range(len(dataset)), batch_size=self.batch_size,
                             shuffle=True, num_workers=0, collate_fn=lambda idx: pairs[idx])
        for batch in batches:
            n = len(batch)
            items = batch[:, 1:]
            order = torch.rand(n, 2).argsort(dim=-1)
            feed = dict(user_id=batch[:, 0], item_id=items.gather(1, order),
                        batch_size=n, phase='train')
            model.optimizer.zero_grad(set_to_none=True)
            scores = model(feed)['prediction']
            restored = torch.zeros_like(scores).scatter_(1, order, scores)
            loss = model.loss({'prediction': restored})
            loss.backward()
            model.optimizer.step()
            losses.append(loss.detach())
        return torch.stack(losses).mean().item()

