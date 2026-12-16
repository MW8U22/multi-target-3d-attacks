# Multi-target evaluation for multi-view 3D object detection

**Companion code for _Breaking the Single-Target Ceiling: Multi-Target Adversarial Ground-Patch Attacks on Multi-View 3D Object Detectors_.**

How much does the choice of targets change a scene-level robustness measurement? The paper compares single-target and multi-target objectives on BEVFormer-tiny, StreamPETR-R50, and SOLOFusion in simulation. It examines how scene density, the choice of detector, and temporal state affect the measured change in car detection performance.

This repository includes all 11 Python source files from the project's `attack/`, `losses/`, and `eval/` directories. It also provides a standalone evaluator for saved detections. The two-frame example below runs on a CPU without a detector, a dataset download, or model weights.

[Quick start](#quick-start) · [Input format](#evaluate-your-own-predictions) · [Metrics](#interpret-the-scores) · [Source guide](#source-guide) · [Scope](#scope-of-the-release)

## Quick start

Use Python 3.10 or later in a virtual environment. Start in the directory where you want to clone the project. If you have already downloaded it, open the `Multi-target` directory and start with the installation command.

```bash
git clone https://github.com/MW8U22/multi-view-3d-evaluation.git
cd multi-view-3d-evaluation/Multi-target
python -m pip install -r requirements.txt
python evaluate.py sample.json
```

The evaluator prints JSON to standard output. Look for `n_frames` equal to **2** and `mean_car_AP` approximately **0.75**. The table shows the per-frame AP values rounded for readability.

| Frame | 0.5 m | 1 m | 2 m | 4 m | Mean car AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 1 | 1 | 1.00 |
| 1 | 0 | 0 | 1 | 1 | 0.50 |

The prediction in frame 0 coincides with the reference center. In frame 1, the centers are 1.5 m apart, so the prediction matches only at 2 m and 4 m. Both frames have equal weight in the final mean.

Run the offline tests from the same directory.

```bash
python -m pytest -q test_nusc_metrics.py test_offline.py
```

The tests use synthetic inputs. The expected result for the supplied tests is **26 passed**.

## Evaluate your own predictions

Save a nonempty JSON array with one object per frame. Each object must contain both arrays shown in [sample.json](sample.json).

```json
[
  {
    "ground_truth": [[0.0, 0.0, 0]],
    "predictions": [[1.5, 0.0, 0.85, 0]]
  }
]
```

| Field | Row layout | Meaning |
| --- | --- | --- |
| `ground_truth` | `[x, y, class_id]` | Ground-truth center and integer class ID |
| `predictions` | `[x, y, confidence, class_id]` | Predicted center, confidence in [0, 1], and integer class ID |

Use finite coordinates in meters in the same coordinate system. The default car class ID is `0`. Use `[]` for an observed frame with no boxes. A missing record requires separate handling because an empty prediction list contributes a zero score.

The following example assumes that your data use class ID 3 for cars and saves the report to `scores.json`.

```bash
python evaluate.py predictions.json --car-label 3 > scores.json
```

The output contains the number of frames, the mean car AP, and a `frames` array in input order. Each frame records the counts `n_gt` and `n_pred`, the score `car_AP`, and the dictionaries `ap_per_threshold` and `recall_per_threshold`. The `frame` field is the zero-based input index.

### Python example

From the `Multi-target` directory, the same evaluator can be called directly.

```python
import json
from pathlib import Path
from evaluate import evaluate

frames = json.loads(Path("sample.json").read_text(encoding="utf-8"))
report = evaluate(frames, car_label=0)
print(round(report["mean_car_AP"], 4))                    # 0.75
print(report["frames"][1]["recall_per_threshold"][2.0])  # 1.0
```

## Interpret the scores

The evaluator computes a **per-frame car AP proxy**. It filters boxes by class, sorts predictions by decreasing confidence, and matches each prediction to the closest unused ground-truth car within the distance threshold. A distance exactly equal to the threshold counts as a match.

For each frame, the evaluator interpolates precision at 11 recall levels and averages AP across the four distances. A frame with no reference cars or no predicted cars receives zero under this convention. The final score averages frames equally. Official nuScenes dataset AP and NDS require a separate benchmark evaluation.

When comparing two runs, align the frames and use the same class ID and inclusion rules. For example, a mean AP change from 0.80 to 0.60 has two common representations.

| Quantity | Calculation | Result |
| --- | --- | ---: |
| Absolute drop in AP points | `100 × (0.80 − 0.60)` | 20 points |
| Relative drop | `100 × (0.80 − 0.60) / 0.80` | 25% |

Table V(A) in the paper uses relative percentages. Table V(B) reports absolute drops in AP points. A negative drop indicates an increase in AP. A relative drop is undefined when the baseline is zero.

### Image diagnostics

[image_metrics.py](image_metrics.py) computes the non-printability score (NPS) and total variation (TV) on a saved RGB image. The example uses a constant image whose color appears in the palette.

```python
import numpy as np
from image_metrics import image_scores

image = np.zeros((4, 4, 3), dtype=float)
palette = np.array([[0, 0, 0], [1, 1, 1]], dtype=float)
print(image_scores(image, palette))  # {'NPS': 0.0, 'TV': 0.0}
```

Supply an `H × W × 3` image with both dimensions at least 2 and a nonempty `K × 3` palette. Use the same color scale for both. NPS averages the distance to the closest palette color. TV sums the mean absolute differences across the horizontal and vertical axes. These measurements alone cannot establish physical print quality.

## Source guide

All paths below are relative to `Multi-target/`.

| Path | Purpose |
| --- | --- |
| [evaluate.py](evaluate.py) | Command-line interface and Python entry point for saved detections |
| [nusc_metrics.py](nusc_metrics.py) | NumPy scoring and aggregation used by the standalone evaluator |
| [image_metrics.py](image_metrics.py) | NumPy measurements for saved RGB images |
| [attack/](attack/) | Target-set selection, multi-target objective, and spatial mask utilities |
| [losses/depth_redirect.py](losses/depth_redirect.py) | Geometry-related terms for DDTA and SCSWR, Eqs. (4) and (5) |
| [losses/mvc_loss.py](losses/mvc_loss.py) | Multi-view consistency loss (MVCL), Eq. (6) |
| [losses/temporal.py](losses/temporal.py) | Temporal objective (TMP), Eq. (7) |
| [losses/physical.py](losses/physical.py) | Printability and total variation terms, Eq. (8) |
| [eval/](eval/) | Detector-output metric adapters and cross-view diagnostics |

The two files named `nusc_metrics.py` serve different callers. The command-line evaluator imports the NumPy file beside `evaluate.py`. The file inside `eval/` also supports detector-specific outputs. The research modules use PyTorch. The dependencies in [requirements.txt](requirements.txt) cover the standalone evaluator and its tests only.

## Scope of the release

The source modules document the objectives and evaluation routines described in the paper. The runnable example verifies the metric calculation on synthetic data. Reproducing the experimental tables also requires detector integration, patch rendering and optimization drivers, model checkpoints, datasets, and the original experimental inputs. These are outside this release.
