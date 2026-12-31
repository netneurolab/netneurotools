"""For testing netneurotools.metrics.bct functionality."""

import pytest
import numpy as np

from netneurotools import metrics

rs = np.random.RandomState(1234)


def test_communicability_bin():
    """Test communicability_bin function."""
    comm = metrics.communicability_bin(rs.choice([0, 1], size=(100, 100)))
    assert comm.shape == (100, 100)

    with pytest.raises(ValueError):
        metrics.communicability_bin(rs.rand(100, 100))

    # weighted networks usually contain zeros, e.g. on the diagonal
    weighted = np.array([[0, 0.5, 0], [0.5, 0, 0.2], [0, 0.2, 0]])
    with pytest.raises(ValueError):
        metrics.communicability_bin(weighted)


def test_communicability_wei():
    """Test communicability_wei function."""
    comm = metrics.communicability_wei(rs.rand(100, 100))
    assert comm.shape == (100, 100)
    assert np.allclose(np.diag(comm), 0)
