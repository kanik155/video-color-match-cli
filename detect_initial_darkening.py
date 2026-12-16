#!/usr/bin/env python3
"""
Detect a sustained drop in global brightness shortly after the first frame(s).

Typical symptom: frame 0–2 look normal, then the whole frame mean luma falls and
stays lower for a while. This script measures per-frame mean L (OpenCV LAB L
channel, 0–255) and applies simple rules:

  1) Baseline: mean L over frames [0, baseline_last] inclusive.
  2) Early segment: mean L over frames [segment_start, segment_end] inclusive.
  3) "Dip" if (baseline - early_mean) >= --min-delta.

  4) "Gradual": frame 0 mean L minus mean L over [--gradual-start..--gradual-end]
     >= --gradual-min (catches slow darkening the segment rule can miss).

  5) Single-frame jump: min step in first --scan-frames <= -min-jump.

Defaults are strict ( tuned for subtle opening darkening).

Example:
  python detect_initial_darkening.py sample/sample2_matched.mp4 -v
  python detect_initial_darkening.py --profile post sample/out/merged.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def per_frame_mean_l(bgr: np.ndarray) -> float:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return float(lab[:, :, 0].mean())


def collect_mean_l(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    vals: list[float] = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        vals.append(per_frame_mean_l(bgr))
    cap.release()
    if not vals:
        raise RuntimeError(f"No frames read: {path}")
    return np.array(vals, dtype=np.float64)


def analyze(
    L: np.ndarray,
    *,
    baseline_last: int,
    segment_start: int,
    segment_end: int,
    min_delta: float,
    scan_frames: int,
    min_jump: float,
    gradual_start: int,
    gradual_end: int,
    gradual_min: float,
) -> dict[str, Any]:
    n = len(L)
    baseline_last = min(baseline_last, n - 1)
    segment_end = min(segment_end, n - 1)
    segment_start = min(max(segment_start, 0), segment_end)

    baseline = float(L[0 : baseline_last + 1].mean())
    early = float(L[segment_start : segment_end + 1].mean())
    dip_size = baseline - early

    scan = min(scan_frames, n)
    if scan >= 2:
        d = np.diff(L[:scan])
        worst_step_idx = int(np.argmin(d))
        worst_step = float(d[worst_step_idx])
    else:
        worst_step_idx = -1
        worst_step = 0.0

    gs = min(max(gradual_start, 0), n - 1)
    ge = min(max(gradual_end, gs), n - 1)
    head0 = float(L[0])
    gradual_body = float(L[gs : ge + 1].mean())
    gradual_drop = head0 - gradual_body
    dip_by_gradual = gradual_drop >= gradual_min

    dip_by_mean = dip_size >= min_delta
    dip_by_jump = worst_step <= -min_jump
    detected = dip_by_mean or dip_by_jump or dip_by_gradual

    return {
        "frame_count": n,
        "baseline_frames": [0, baseline_last],
        "baseline_mean_L": baseline,
        "segment_frames": [segment_start, segment_end],
        "segment_mean_L": early,
        "dip_baseline_minus_segment": dip_size,
        "dip_by_mean_threshold": dip_by_mean,
        "scan_frames": scan,
        "worst_single_step_L": worst_step,
        "worst_step_after_frame": worst_step_idx,
        "dip_by_jump_threshold": dip_by_jump,
        "gradual_frames": [gs, ge],
        "gradual_head0_minus_body": gradual_drop,
        "dip_by_gradual_threshold": dip_by_gradual,
        "detected_initial_darkening": detected,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path, nargs="+", help="Video file(s) to analyze")
    p.add_argument(
        "--profile",
        choices=("strict", "post"),
        default="strict",
        help="strict=raw-footprint sensitivity; post=after heavy grade+H.264 (looser)",
    )
    p.add_argument(
        "--baseline-last",
        type=int,
        default=0,
        metavar="I",
        help="Last frame index (inclusive) for baseline mean L (0 = frame 0 only; stricter)",
    )
    p.add_argument(
        "--segment-start",
        type=int,
        default=3,
        help="First frame index for early post-intro segment",
    )
    p.add_argument(
        "--segment-end",
        type=int,
        default=22,
        help="Last frame index (inclusive) for early segment mean",
    )
    p.add_argument(
        "--min-delta",
        type=float,
        default=0.48,
        help="Flag if (baseline_mean_L - segment_mean_L) >= this (LAB L 0-255)",
    )
    p.add_argument(
        "--scan-frames",
        type=int,
        default=36,
        help="Consider single-frame drops only within first this many frames",
    )
    p.add_argument(
        "--min-jump",
        type=float,
        default=0.32,
        help="Also flag if any single step L[i]-L[i-1] <= -this in scan window",
    )
    p.add_argument(
        "--gradual-start",
        type=int,
        default=4,
        help="Gradual rule: body mean starts at this frame index",
    )
    p.add_argument(
        "--gradual-end",
        type=int,
        default=18,
        help="Gradual rule: body mean ends at this frame index (inclusive)",
    )
    p.add_argument(
        "--gradual-min",
        type=float,
        default=0.28,
        help="Flag if L[0] - mean(L[gradual-start..gradual-end]) >= this",
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Write per-frame index,mean_L to this CSV",
    )
    p.add_argument("--json", action="store_true", help="Print one JSON object per file")
    p.add_argument("-v", "--verbose", action="store_true", help="Print per-frame mean L")
    args = p.parse_args()

    if args.profile == "post":
        thr = dict(
            baseline_last=0,
            segment_start=3,
            segment_end=22,
            min_delta=1.28,
            scan_frames=36,
            min_jump=0.62,
            gradual_start=4,
            gradual_end=18,
            gradual_min=1.22,
        )
    else:
        thr = dict(
            baseline_last=args.baseline_last,
            segment_start=args.segment_start,
            segment_end=args.segment_end,
            min_delta=args.min_delta,
            scan_frames=args.scan_frames,
            min_jump=args.min_jump,
            gradual_start=args.gradual_start,
            gradual_end=args.gradual_end,
            gradual_min=args.gradual_min,
        )

    all_rows: list[dict[str, Any]] = []
    for vid in args.video:
        path = vid.expanduser().resolve()
        if not path.is_file():
            print(f"not a file: {path}", file=sys.stderr)
            return 1
        L = collect_mean_l(path)
        if args.csv and len(args.video) == 1:
            with open(args.csv, "w", newline="") as fp:
                w = csv.writer(fp)
                w.writerow(["frame", "mean_L"])
                for i, v in enumerate(L):
                    w.writerow([i, f"{v:.6f}"])

        rep = analyze(L, **thr)
        rep["file"] = str(path)
        all_rows.append(rep)

        if args.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            d = rep
            print(f"\n== {path.name} == (profile={args.profile})")
            print(f"  frames: {d['frame_count']}")
            print(
                f"  baseline L (frames {d['baseline_frames'][0]}-{d['baseline_frames'][1]}): "
                f"{d['baseline_mean_L']:.4f}"
            )
            print(
                f"  early segment L (frames {d['segment_frames'][0]}-{d['segment_frames'][1]}): "
                f"{d['segment_mean_L']:.4f}"
            )
            print(f"  baseline - segment: {d['dip_baseline_minus_segment']:.4f}")
            print(
                f"  gradual L[0]-body (frames {d['gradual_frames'][0]}-{d['gradual_frames'][1]}): "
                f"{d['gradual_head0_minus_body']:.4f}"
            )
            print(
                f"  worst single drop in first {d['scan_frames']} frames: "
                f"{d['worst_single_step_L']:.4f} (after frame {d['worst_step_after_frame']})"
            )
            print(
                f"  DETECTED initial darkening: {d['detected_initial_darkening']} "
                f"(mean={d['dip_by_mean_threshold']}, jump={d['dip_by_jump_threshold']}, "
                f"gradual={d['dip_by_gradual_threshold']})"
            )
            if args.verbose:
                for i, v in enumerate(L):
                    print(f"    {i:4d}  {v:.4f}")

    if args.csv and len(args.video) > 1:
        print("warning: --csv ignored when multiple videos given", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
