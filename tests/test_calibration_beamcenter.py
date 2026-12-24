import numpy as np
import pytest

from pgixs_python.calibration.beamcenter import find_center

SHAPE = (1100, 1050)


def _standard(cx, cy):
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]]
    r = np.hypot(x - cx, y - cy)
    img = 20 + 200 * np.exp(-r / 150)
    for k in range(1, 8):
        img += 150 / k * np.exp(-((r - 128 * k) ** 2) / 2 / 4**2)
    img[r < 50] = 0
    img = np.random.default_rng(0).poisson(img).astype(np.float32)
    img[512:550] = np.nan
    img[:, 514:526] = np.nan
    return img


@pytest.mark.parametrize("cx, cy", [(241.3, 530.6), (520.8, 700.2)])  # inside a horizontal / the vertical gap
def test_find_center_needs_no_starting_point_and_bridges_gaps(cx, cy):
    (x, y), sigma, visible = find_center(_standard(cx, cy))
    assert np.hypot(x - cx, y - cy) < 0.1
    assert max(sigma) < 0.1
    assert visible > 0.55


@pytest.mark.parametrize(
    "image",
    [np.random.default_rng(0).poisson(5, SHAPE).astype(np.float32), np.zeros(SHAPE), np.full(SHAPE, np.nan)],
    ids=["noise", "empty", "all-gap"],
)
def test_find_center_refuses_an_image_without_rings(image):
    with pytest.raises(ValueError, match="no reliable center"):
        find_center(image)
