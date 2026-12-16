# Multi-view 3D evaluation

Offline metrics for **Breaking the Single-Target Ceiling: Multi-Target Adversarial Ground-Patch Attacks on Multi-View 3D Object Detectors**.

This release lets readers check the per-frame car detection metric using saved predictions. It includes a small synthetic example, unit tests and two image quality measurements. It does not contain detector inference, model weights, datasets or optimization code. The example verifies the calculation and does not reproduce the paper's experimental tables.

## Run the example

Use Python 3.10 or later. The evaluator requires NumPy. The test suite also uses pytest.

```bash
python -m pip install -r requirements.txt
python evaluate.py sample.json
python -m pytest -q
```

Expected results, rounded for display

| Frame | AP at 0.5 m | AP at 1 m | AP at 2 m | AP at 4 m | Mean AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 1 | 1 | 1.00 |
| 1 | 0 | 0 | 1 | 1 | 0.50 |

The two frames contribute equally to the final **0.75**. In frame 1 the center error is 1.5 m, so only the last two thresholds count it as a match.

## Saved detection format

The input is a JSON array with one object per frame. See [sample.json](sample.json).

| Field | Each row |
| --- | --- |
| `ground_truth` | `[x, y, class_id]` |
| `predictions` | `[x, y, confidence, class_id]` |

Use the same coordinate system for both sets of centers, with distances in meters. Confidence scores range from 0 to 1. The default car class ID is 0. Choose another integer with `--car-label`. Use an empty array for an empty set of boxes. Missing records require separate handling before evaluation.

## Metric interpretation

- [nusc_metrics.py](nusc_metrics.py) retains the original NumPy scoring and aggregation routines. Predictions are sorted by descending confidence. Each prediction can match one nearest unused reference car within the inclusive distance threshold.
- Precision is interpolated at 11 recall levels from 0 to 1. The frame score averages the four AP values. Frames with no reference cars or no car predictions receive zero under this convention.
- The output is a **per-frame AP proxy** on the 0–1 scale. Official nuScenes dataset AP and NDS require separate benchmark evaluation. The helper for reading official summaries only parses existing values.
- For two aligned sets of frames, a change from 0.8 to 0.6 corresponds to an absolute drop of 20 AP points and a relative drop of 25%. The `abs_drop` field uses the original 0–1 scale. Relative differences at a zero baseline have no meaningful percentage interpretation.

## Image diagnostics

[image_metrics.py](image_metrics.py) is a standalone NumPy implementation for saved images. It returns mean distance to the nearest palette color (NPS) and the sum of mean horizontal and vertical absolute differences (TV). Supply an RGB image in H × W × 3 layout and an explicit K × 3 palette in matching units. Use the same palette and scale for comparisons. These offline measurements cannot establish physical print quality.

All inputs in the tests are synthetic.
