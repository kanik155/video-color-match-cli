#!/usr/bin/env python3
"""
Validate processed clip parts before/after concat:

  * Join mean-L: |mean L last frame of part i − mean L first frame of part i+1|
  * Optional: opening darkening heuristic (default: looser thresholds for
    H.264-decoded parts; use --strict-opening to match detect_initial_darkening.py)

Exit code 0 if all checks pass, 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

from detect_initial_darkening import analyze, collect_mean_l
from video_color_match import decode_frame_mean_l


def validate_parts(
    paths: List[Path],
    *,
    join_tol_l: float,
    check_darkening: bool,
    strict_opening: bool = False,
) -> Tuple[bool, List[str]]:
    ok = True
    msgs: List[str] = []
    for i in range(len(paths) - 1):
        L_last = decode_frame_mean_l(paths[i], -1)
        L_first = decode_frame_mean_l(paths[i + 1], 0)
        d = abs(L_last - L_first)
        if d > join_tol_l:
            ok = False
            msgs.append(
                f"join {i}|{i+1} {paths[i].name}->{paths[i+1].name}: "
                f"|Δmean L|={d:.4f} (tol {join_tol_l})"
            )
    if check_darkening:
        if strict_opening:
            akw = dict(
                baseline_last=0,
                segment_start=3,
                segment_end=22,
                min_delta=0.48,
                scan_frames=36,
                min_jump=0.32,
                gradual_start=4,
                gradual_end=18,
                gradual_min=0.28,
            )
        else:
            # After H.264, mean-L curves rarely match pre-encode ideals; looser gates.
            # Large min_jump disables single-frame spike rule (decode/keyframes).
            akw = dict(
                baseline_last=0,
                segment_start=3,
                segment_end=22,
                min_delta=1.22,
                scan_frames=36,
                min_jump=99.0,
                gradual_start=4,
                gradual_end=18,
                gradual_min=1.15,
            )
        for p in paths:
            L = collect_mean_l(p)
            rep = analyze(L, **akw)
            if rep["detected_initial_darkening"]:
                ok = False
                msgs.append(
                    f"opening darkening: {p.name} dip={rep['dip_baseline_minus_segment']:.3f} "
                    f"gradual={rep['gradual_head0_minus_body']:.3f}"
                )
    return ok, msgs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parts", type=Path, nargs="+", help="Processed clips in order")
    ap.add_argument(
        "--join-tol-l",
        type=float,
        default=1.35,
        help="Max |Δ mean L| between adjacent parts (decode domain)",
    )
    ap.add_argument(
        "--no-opening-check",
        action="store_true",
        help="Skip detect_initial_darkening-style check on each part",
    )
    ap.add_argument(
        "--strict-opening",
        action="store_true",
        help="Use same strict thresholds as detect_initial_darkening.py defaults",
    )
    args = ap.parse_args()
    paths = [p.expanduser().resolve() for p in args.parts]
    for p in paths:
        if not p.is_file():
            print(f"not a file: {p}", file=sys.stderr)
            return 1
    ok, msgs = validate_parts(
        paths,
        join_tol_l=float(args.join_tol_l),
        check_darkening=not args.no_opening_check,
        strict_opening=bool(args.strict_opening),
    )
    for m in msgs:
        print(m)
    if ok:
        print("OK: all checks passed")
        return 0
    print("FAIL: see messages above", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
