"""One binary pairwise message-passing layer with an additive linear trace readout."""
import numpy as np
import torch
from torch import nn

from .pairwise import pack_adjacency


def pack_binary_named(ids, adjacency):
    ids = np.asarray(ids)
    r, basis, mass = pack_adjacency(adjacency)
    i, j = np.where(adjacency)
    hi, lo = np.maximum(ids[i], ids[j]), np.minimum(ids[i], ids[j])
    pair = torch.zeros_like(r)
    pair[r == 1] = torch.as_tensor(hi * (hi - 1) // 2 + lo + 1)
    return r, basis, mass, pair


class AdditivePairwise(nn.Module):
    def __init__(self, width=16, n=73):
        super().__init__()
        self.skip = nn.Embedding(3, width)
        self.left = nn.Parameter(torch.randn(3, width)*.25)
        self.right = nn.Parameter(torch.randn(3, width)*.25)
        self.contact_ids = nn.Embedding(n*(n-1)//2+1, width, padding_idx=0)
        nn.init.zeros_(self.contact_ids.weight)
        self.pair = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU())
        self.norm = nn.BatchNorm1d(width, affine=False)
        self.readout = nn.Linear(width, 1)

    def pair_states(self, packed):
        r, basis, mass, ix, num, pid = packed
        kernels = (self.left[:, None, :] * self.right[None, :, :]).flatten(0, 1)
        message = (basis @ kernels) / basis.sum(1, keepdim=True).sqrt()
        local = self.skip(r) + self.contact_ids(pid)
        return self.pair(torch.cat((local, message), 1))

    def trace_scores(self, packed):
        _, _, mass, ix, num, _ = packed
        h = self.pair_states(packed)
        pooled = h.new_zeros(num, h.size(1)).index_add_(0, ix, mass[:, None]*h)
        return self.readout(self.norm(pooled)).flatten()

    @torch.no_grad()
    def explain(self, packed):
        """Use the frozen training moments to express the score as bias + pair terms."""
        if self.training:
            raise ValueError("Explain in evaluation mode with frozen training statistics")
        _, _, mass, _, _, _ = packed
        eff = self.readout.weight.flatten() / (self.norm.running_var + self.norm.eps).sqrt()
        contributions = mass * ((self.pair_states(packed) - self.norm.running_mean) @ eff)
        return self.readout.bias[0], contributions
