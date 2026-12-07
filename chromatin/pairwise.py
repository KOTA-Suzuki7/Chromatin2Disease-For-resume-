"""Pack the exact nine two-step relation counts for each ordered locus pair."""
import numpy as np
import torch


def pack_adjacency(adjacency):
    """Group identical anonymous pairs. Preserve every contact for its locus-pair ID."""
    edge = np.asarray(adjacency, dtype=bool)
    n = len(edge)
    if not 1 <= n <= 255 or edge.shape != (n, n) or edge.diagonal().any() or not np.array_equal(edge, edge.T):
        raise ValueError("Expected a simple undirected graph with 1..255 nodes")
    binary = edge.astype(np.int32)
    degree = binary.sum(1, dtype=np.int32)
    relation = 2 - binary - 2 * np.eye(n, dtype=np.int32)
    common = binary @ binary
    # Pack four small integers per pair to group and sort equivalent neighborhoods.
    code = ((relation * 256 + degree[:, None]) * 256 + degree[None, :]) * 256 + common
    keys, freq = np.unique(code, return_counts=True)
    common = keys % 256
    degree_j = (keys // 256) % 256
    degree_i = (keys // 65536) % 256
    relation = keys // 16777216
    diagonal, contact, other = (relation == k for k in range(3))
    contact = contact.astype(np.int32)
    # Number of intermediates k for each (relation i-k, relation k-j) combination.
    basis = np.stack([
        diagonal, contact, other,
        contact, common, degree_i - contact - common,
        other, degree_j - contact - common, n - 2 + diagonal - degree_i - degree_j + 2 * contact + common,
    ], axis=1)
    assert np.all(basis >= 0) and np.all(basis.sum(1) == n)
    anonymous = np.flatnonzero(relation != 1)
    named = np.searchsorted(keys, code[edge])
    rows = np.r_[anonymous, named]
    counts = np.r_[freq[anonymous], np.ones(len(named), dtype=int)]
    return (torch.from_numpy(relation[rows].astype(np.int64)),
            torch.from_numpy(basis[rows].astype(np.float32)),
            torch.from_numpy((counts / (n*n)).astype(np.float32)))


def collate(packs):
    relation, basis, mass, pair_ids = map(torch.cat, zip(*packs))
    lengths = torch.tensor([len(pack[0]) for pack in packs])
    trace = torch.repeat_interleave(torch.arange(len(packs)), lengths)
    return relation, basis, mass, trace, len(packs), pair_ids
