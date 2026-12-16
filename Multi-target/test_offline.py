"""Input and end-to-end checks using only synthetic data."""
import json
from pathlib import Path

import numpy as np
import pytest

from evaluate import evaluate
from image_metrics import image_scores


def test_example():
    data = json.loads(Path(__file__).with_name("sample.json").read_text())
    out = evaluate(data)
    assert out["mean_car_AP"] == pytest.approx(0.75)
    assert out["frames"][1]["car_AP"] == pytest.approx(0.5)


def test_empty_frame():
    assert evaluate([{"predictions": [], "ground_truth": []}])["mean_car_AP"] == 0


@pytest.mark.parametrize("record", [
    [], [{"predictions": [[1, 2, 1.5, 0]], "ground_truth": []}],
    [{"predictions": [[1, 2, 0.5, 0.6]], "ground_truth": []}],
    [{"predictions": [[float("nan"), 2, 0.9, 0]], "ground_truth": []}],
    [{"predictions": [], "ground_truth": [[0, 1]]}],
])
def test_invalid_input(record):
    with pytest.raises(ValueError):
        evaluate(record)


def test_rgb_metrics():
    colors = [[0., 0., 0.], [1., 1., 1.]]
    im = np.zeros((2, 2, 3))
    assert image_scores(im, colors) == {"NPS": 0.0, "TV": 0.0}
    im[1, :, :] = 1.
    assert image_scores(im, colors) == {"NPS": 0.0, "TV": 1.0}
    im[:] = 0.5
    assert image_scores(im, colors)["NPS"] == pytest.approx(np.sqrt(3)/2)


def test_non_rgb_rejected():
    with pytest.raises(ValueError):
        image_scores(np.zeros((5, 5)), [[0., 0., 0.]])
