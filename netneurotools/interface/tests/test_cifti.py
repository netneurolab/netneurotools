"""Tests for CIFTI surface extraction."""

import nibabel as nib
import numpy as np

from netneurotools.interface import extract_cifti_surface


def test_extract_cifti_surface_masked_vertices():
    """Keep the full mesh size even when the last vertices are masked."""
    left = nib.cifti2.BrainModelAxis.from_surface([0, 2], 3, "CortexLeft")
    right = nib.cifti2.BrainModelAxis.from_surface([1, 2], 5, "CortexRight")
    axis = left + right
    data = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32)

    lh = extract_cifti_surface(data, axis, "CIFTI_STRUCTURE_CORTEX_LEFT")
    rh = extract_cifti_surface(data, axis, "CIFTI_STRUCTURE_CORTEX_RIGHT")

    np.testing.assert_array_equal(lh, [[1, 5], [0, 0], [2, 6]])
    np.testing.assert_array_equal(rh, [[0, 0], [3, 7], [4, 8], [0, 0], [0, 0]])
    assert rh.dtype == data.dtype
