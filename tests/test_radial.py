import numpy as np

from pgixs_python.averaging.radial import build_radius_bin_map, radius_average


def test_radius_bin_map_uses_one_based_center_like_matlab():
    q_map = np.ones((3, 3), dtype=np.float32)

    radius_map = build_radius_bin_map(q_map, center=(2, 2))

    assert radius_map.is_valid
    assert radius_map.n_bins == 2
    assert radius_map.bin_index[1, 1] == 0
    assert np.isclose(radius_map.r_axis[0], 0)


def test_radius_average_reports_gap_coverage():
    q_map = np.ones((3, 3), dtype=np.float32)
    data = np.ones((3, 3), dtype=np.float32)
    data[0, 1] = np.nan
    data[1, 0] = np.nan

    radius_map = build_radius_bin_map(q_map, center=(2, 2))
    result = radius_average(data, radius_map)

    assert result.intensity.shape == (2,)
    assert result.counts[0] == 1
    assert result.geom_counts[0] == 1
    assert result.counts[1] == 6
    assert result.geom_counts[1] == 8
    assert np.isclose(result.coverage[1], 0.75)


def test_radius_average_respects_geom_mask():
    q_map = np.ones((3, 3), dtype=np.float32)
    data = np.ones((3, 3), dtype=np.float32)
    geom_mask = np.ones((3, 3), dtype=bool)
    geom_mask[0, :] = False

    radius_map = build_radius_bin_map(q_map, center=(2, 2), geom_mask=geom_mask)
    result = radius_average(data, radius_map)

    assert np.sum(result.geom_counts) == 6
    assert np.all(result.coverage == 1)


def _textured_ring(shape=(401, 401), center=(201.0, 201.0)):
    """A ring whose intensity depends on azimuth (strongest straight up)."""

    rows, cols = np.mgrid[1 : shape[0] + 1, 1 : shape[1] + 1].astype(np.float64)
    radius = np.hypot(cols - center[0], rows - center[1])
    up = np.cos(np.arctan2(cols - center[0], -(rows - center[1])) / 2.0) ** 4
    image = 10.0 + 1000.0 * np.exp(-0.5 * ((radius - 120.0) / 6.0) ** 2) * (0.2 + up)
    return image.astype(np.float32), radius, center


def test_fill_gaps_equals_plain_mean_without_missing_pixels():
    image, _, center = _textured_ring()
    radius_map = build_radius_bin_map(np.ones_like(image), center=center)

    plain = radius_average(image, radius_map)
    filled = radius_average(image, radius_map, fill_gaps=True)

    assert np.allclose(filled.intensity, plain.intensity, rtol=1e-5)
    assert np.allclose(filled.fill_fraction, 0.0)
    assert plain.fill_fraction is None


def test_fill_gaps_recovers_textured_ring_cut_by_a_gap():
    image, _, center = _textured_ring()
    radius_map = build_radius_bin_map(np.ones_like(image), center=center)
    truth = radius_average(image, radius_map).intensity
    gapped = image.copy()
    gapped[100:112, :] = np.nan  # horizontal module gap across the strong side of the ring

    plain = radius_average(gapped, radius_map)
    filled = radius_average(gapped, radius_map, fill_gaps=True)

    ring = slice(105, 135)
    plain_error = np.abs(plain.intensity[ring] / truth[ring] - 1.0).max()
    filled_error = np.abs(filled.intensity[ring] / truth[ring] - 1.0).max()
    assert plain_error > 0.05
    assert filled_error < plain_error / 3.0
    assert filled.fill_fraction[ring].max() > 0.01
    # The measured-pixel diagnostics are not touched by the fill.
    assert np.array_equal(filled.counts, plain.counts)
    assert np.allclose(filled.coverage, plain.coverage, equal_nan=True)


def test_fill_gaps_leaves_wide_missing_regions_out():
    image, _, center = _textured_ring()
    radius_map = build_radius_bin_map(np.ones_like(image), center=center)
    half = image.copy()
    half[:201, :] = np.nan  # e.g. everything on one side of the horizon

    plain = radius_average(half, radius_map)
    filled = radius_average(half, radius_map, fill_gaps=True)

    ring = slice(105, 135)
    assert np.allclose(filled.intensity[ring], plain.intensity[ring], rtol=0.02)
    assert filled.fill_fraction[ring].max() < 0.02


def test_fill_gaps_rejects_median():
    image, _, center = _textured_ring()
    radius_map = build_radius_bin_map(np.ones_like(image), center=center)

    try:
        radius_average(image, radius_map, use_median=True, fill_gaps=True)
    except ValueError as exc:
        assert "mean" in str(exc)
    else:
        raise AssertionError("fill_gaps with the median must be rejected")
