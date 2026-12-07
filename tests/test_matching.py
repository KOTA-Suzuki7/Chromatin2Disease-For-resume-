import numpy as np

from chromatin import dataset


def test_paired_bags_have_the_same_observed_loci(monkeypatch):
    # Two eligible matches and a sub-threshold match per run. Reverse the order
    # of control and treated masks so matching by input order would fail.
    blocks = [np.arange(start, start + 40) for start in (0, 20)]
    short = np.arange(36)
    masks = [blocks[0], blocks[1], short, blocks[1], blocks[0], short] * 2
    labels = np.tile([0, 0, 0, 1, 1, 1], 2)
    runs = np.repeat([1, 2], 6)
    coordinates = [(mask, None) for mask in masks]
    monkeypatch.setattr(dataset, "binary_graph", lambda coords, trace, shared: shared.copy())
    pairs, pair_runs, shared = dataset.match_graphs(np.arange(12), labels, runs, coordinates)
    bags = dataset.make_bags(pairs, pair_runs, 2, 225)
    assert bags.shape == (2, 2, 2)
    assert np.unique(bags).size == bags.size
    for controls, treated in bags:
        assert np.all(labels[controls] == 0) and np.all(labels[treated] == 1)
        assert np.unique(runs[np.r_[controls, treated]]).size == 1
        for a, b in zip(controls, treated):
            expected = np.intersect1d(masks[a], masks[b])
            assert len(expected) >= 37
            np.testing.assert_array_equal(shared[a], expected)
            np.testing.assert_array_equal(shared[b], expected)
