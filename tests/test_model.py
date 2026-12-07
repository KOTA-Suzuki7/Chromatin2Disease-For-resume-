import numpy as np
import torch

from chromatin.dataset import binary_graph
from chromatin.model import AdditivePairwise, pack_binary_named
from chromatin.pairwise import collate


def test_changing_lengths_without_changing_contacts_has_no_effect():
    ids = np.array([0, 1, 5, 9])
    xyz = np.array([[0.,0,0],[60.,0,0],[145.,0,0],[800.,0,0]])
    g = binary_graph([(ids, xyz)], 0, ids)
    scaled = binary_graph([(ids, xyz*1.5)], 0, ids)
    for x, y in zip(g,scaled):
        torch.testing.assert_close(x,y)
    # Loci 0 and 1 are adjacent so the only contacts are 0-5 and 1-5 (zero-based).
    assert sorted(g[-1][g[0]==1].tolist()) == [11,11,12,12]
    assert (g[-1][g[0]!=1]==0).all()


def test_exact_additive_readout_and_permutation_invariance():
    torch.manual_seed(37)
    ids = np.array([1,8,10,17])
    a = np.array([[0,1,0,0],[1,0,0,1],[0,0,0,0],[0,1,0,0]],bool)
    perm = [2,0,3,1]
    data = collate([pack_binary_named(ids,a),pack_binary_named(ids[perm],a[perm][:,perm])])
    m = AdditivePairwise()
    with torch.no_grad():
        m.contact_ids.weight[1:].normal_()
        m.norm.running_var.uniform_(.01,.6)
        m.norm.running_mean.normal_()
    m.eval()
    z = m.trace_scores(data)
    b, c = m.explain(data)
    torch.testing.assert_close(z, b+torch.zeros(2).index_add_(0,data[3],c))
    torch.testing.assert_close(z[0],z[1])
    torch.testing.assert_close(z.mean(),b+c.sum()/2)
