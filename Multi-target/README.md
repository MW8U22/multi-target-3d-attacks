# Multi-target evaluation for multi-view 3D object detection
image_metrics.py computes the non-printability score (NPS) and total variation (TV) on a saved RGB image. The example uses a constant image whose color appears in the palette.
python
import numpy as np
from image_metrics import image_scores
image = np.zeros((4, 4, 3), dtype=float)
palette = np.array([[0, 0, 0], [1, 1, 1]], dtype=float)
print(image_scores(image, palette))  # {'NPS': 0.0, 'TV': 0.0}

Supply an H × W × 3 image with both dimensions at least 2 and a nonempty K × 3 palette. Use the same color scale for both. NPS averages the distance to the closest palette color. TV sums the mean absolute differences across the horizontal and vertical axes. These measurements alone cannot establish physical print quality.
Source guide
All paths below are relative to Multi-target/.
Path
Purpose

evaluate.py
Command-line interface and Python entry point for saved detections
nusc_metrics.py
NumPy scoring and aggregation used by the standalone evaluator
image_metrics.py
NumPy measurements for saved RGB images
attack/
Target-set selection, multi-target objective, and spatial mask utilities
losses/depth_redirect.py
Geometry-related terms for DDTA and SCSWR, Eqs. (4) and (5)
losses/mvc_loss.py
Multi-view consistency loss (MVCL), Eq. (6)
losses/temporal.py
Temporal objective (TMP), Eq. (7)
losses/physical.py
Printability and total variation terms, Eq. (8)
eval/
Detector-output metric adapters and cross-view diagnostics
The two files named nusc_metrics.py serve different callers. The command-line evaluator imports the NumPy file beside evaluate.py. The file inside eval/ also supports detector-specific outputs. The research modules use PyTorch. The dependencies in requirements.txt cover the standalone evaluator and its tests only.
Scope of the release
The source modules document the objectives and evaluation routines described in the paper. The runnable example verifies the metric calculation on synthetic data. Reproducing the experimental tables also requires detector integration, patch rendering and optimization drivers, model checkpoints, datasets, and the original experimental inputs. These are outside this release.
[image_metrics.py](image_metrics.py) is a standalone NumPy implementation for saved images. It returns mean distance to the nearest palette color (NPS) and the sum of mean horizontal and vertical absolute differences (TV). Supply an RGB image in H × W × 3 layout and an explicit K × 3 palette in matching units. Use the same palette and scale for comparisons. These offline measurements cannot establish physical print quality.

All inputs in the tests are synthetic.
