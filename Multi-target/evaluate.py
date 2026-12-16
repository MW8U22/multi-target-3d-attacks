"""Score one or more frames of saved car detections with the 11-point proxy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from nusc_metrics import compute_car_metrics


def rows(frame, key, columns):
    values = frame[key]
    if not isinstance(values, list):
        raise ValueError(f"{key} must be a list")
    for row in values:
        if not isinstance(row, list) or len(row) != columns:
            raise ValueError(f"Each {key} row must have {columns} entries")
        if not all(type(x) in (float, int) and math.isfinite(x) for x in row):
            raise ValueError(f"{key} values must be finite numbers")
        if type(row[-1]) is not int:
            raise ValueError("Class IDs must be integers")
        if columns == 4 and not 0 <= row[2] <= 1:
            raise ValueError("Prediction scores must be in [0, 1]")
    return np.asarray(values, dtype=np.float64).reshape(-1, columns)


def evaluate(frames, car_label=0):
    if not isinstance(frames, list) or not frames:
        raise ValueError("Provide a nonempty JSON array of frames")
    results = []
    for i, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"Frame {i} must be an object")
        pred = rows(frame, "predictions", 4)
        gt = rows(frame, "ground_truth", 3)
        m = compute_car_metrics(pred[:, :2], pred[:, 2], pred[:, 3].astype(int),
                                gt[:, :2], gt[:, 2].astype(int), car_class_idx=car_label)
        results.append({"frame": i, **m.to_dict()})
    return {"n_frames": len(results),
            "mean_car_AP": float(np.mean([m["car_AP"] for m in results])),
            "frames": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON array of frames")
    parser.add_argument("--car-label", type=int, default=0)
    args = parser.parse_args()
    try:
        frames = json.loads(args.input.read_text(encoding="utf-8"))
        print(json.dumps(evaluate(frames, args.car_label), indent=2, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
