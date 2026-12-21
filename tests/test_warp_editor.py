"""Tests for the warp editor's flatten helper.

Only :func:`tools.warp_editor.flatten_page` is exercised; building the Tk
window needs a display, so the test is skipped where tkinter is unavailable.
"""

import numpy as np
import pytest

pytest.importorskip("tkinter")

from tools import warp_editor  # noqa: E402

from tests.synth import synthetic_page  # noqa: E402


def _full_image_quad(shape: tuple[int, ...]) -> np.ndarray:
    height, width = shape[:2]
    return np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        np.float32,
    )


def test_flatten_page_returns_upright_image():
    synth = synthetic_page(seed=3)
    grey = warp_editor.flatten_page(
        synth.image, _full_image_quad(synth.image.shape), False
    )
    assert grey.ndim == 2
    assert grey.dtype == np.uint8

    binary = warp_editor.flatten_page(
        synth.image, _full_image_quad(synth.image.shape), True
    )
    assert set(np.unique(binary)) <= {0, 255}


def test_flatten_page_rejects_bowtie_quad():
    synth = synthetic_page(seed=3)
    height, width = synth.image.shape[:2]
    bowtie = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width / 2, 0.1 * height],
            [width / 2, height - 1],
        ],
        np.float32,
    )
    with pytest.raises(warp_editor.QuadRejected):
        warp_editor.flatten_page(synth.image, bowtie, False)
