import numpy as np
import pytest

from layered_representation.appearance import estimate_appearance, recolor


@pytest.mark.parametrize("width", [0, 4])
def test_layer_estimates_recombine_and_keep_background(width):
    source = np.linspace(0.1, 0.9, 12 * 14 * 3).reshape(12, 14, 3)
    mask = np.zeros(source.shape[:2], dtype=bool)
    mask[2:10, 3:11] = True

    albedo, shading = estimate_appearance(source, mask, boundary_width=width)
    np.testing.assert_allclose((albedo * shading[..., None])[mask], source[mask])
    assert np.all(shading[~mask] == 0)

    edited = recolor(source, mask, shading, np.array([0.1, 0.6, 0.8]))
    np.testing.assert_array_equal(edited[~mask], source[~mask])
    assert not np.array_equal(edited[mask], source[mask])
