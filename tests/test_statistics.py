import numpy as np

from as_mgr.statistics import adjust_pvalues, paired_rank_biserial, unpaired_rank_biserial


def test_rank_biserial_directions():
    assert paired_rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert paired_rank_biserial(np.array([-1.0, -2.0, -3.0])) == -1.0
    assert unpaired_rank_biserial(np.array([5.0, 6.0]), np.array([1.0, 2.0])) == 1.0


def test_adjustment_preserves_shape():
    adjusted = adjust_pvalues([0.01, 0.04, 0.8], "bh")
    assert adjusted.shape == (3,)
    assert np.all(adjusted >= np.array([0.01, 0.04, 0.8]))
