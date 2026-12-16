#!/usr/bin/env python3
"""
Video colour stabilisation CLI.

Supports two modes:

1. **Single video** — stabilise brightness/colour within one clip, optionally
   matching a reference image (e.g. the generation prompt's first-frame PNG).

2. **Multi-clip sequence** — match colours across ordered clips, validate
   boundaries, concatenate, then detrend the merged output.

Examples::

    # Single video detrend (stabilise in-place brightness)
    python sequence_color_match.py -o out/stable.mp4 input.mp4

    # Single video + match to reference PNG brightness
    python sequence_color_match.py -o out/stable.mp4 --ref-image ref.png input.mp4

    # Multi-clip sequence
    python sequence_color_match.py -o out/merged.mp4 clip1.mp4 clip2.mp4 clip3.mp4
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from validate_sequence_parts import validate_parts
from video_color_match import (
    OpeningLiftScope,
    _read_video_meta,
    decode_frame_mean_l,
    detrend_video,
    match_videos,
)

logger = logging.getLogger(__name__)


def natural_sort_paths(paths: List[Path]) -> List[Path]:
    def key(p: Path) -> list:
        return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.stem)]
    return sorted(paths, key=key)


def concat_ffmpeg(parts: List[Path], out: Path, crf: int, preset: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    list_path = out.parent / "._concat_list.txt"
    with open(list_path, "w", encoding="utf-8") as fp:
        for p in parts:
            fp.write(f"file '{p.resolve()}'\n")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "concat", "-safe", "0", "-i", str(list_path),
             "-c", "copy", str(out)],
            check=True, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError:
        logger.info("concat -c copy failed, re-encoding")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "concat", "-safe", "0", "-i", str(list_path),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-tune", "film",
             "-crf", str(crf), "-preset", preset,
             "-c:a", "aac", "-b:a", "192k", str(out)],
            check=True)
    finally:
        list_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Single-video stabilisation
# ---------------------------------------------------------------------------

def run_single(
    input_path: Path, output: Path, *,
    ref_image: Path | None = None,
    crf: int = 18, preset: str = "medium",
    smooth_window: int = 31, max_correction: float = 20.0,
) -> None:
    """Stabilise a single video's brightness/colour, optionally toward a reference image."""
    target_bgr: np.ndarray | None = None
    if ref_image is not None:
        img = cv2.imread(str(ref_image))
        if img is None:
            raise FileNotFoundError(f"Cannot read reference image: {ref_image}")
        target_bgr = img.astype(np.float64).reshape(-1, 3).mean(axis=0)
        logger.info("Reference image %s → target BGR [%.1f, %.1f, %.1f]",
                    ref_image.name, target_bgr[0], target_bgr[1], target_bgr[2])

    output.parent.mkdir(parents=True, exist_ok=True)
    detrend_crf = max(4, crf - 8)
    detrend_video(
        input_path, output,
        crf=detrend_crf, preset=preset,
        smooth_window=smooth_window,
        max_correction=max_correction,
        target_mean_bgr=target_bgr,
    )


# ---------------------------------------------------------------------------
# Multi-clip sequence
# ---------------------------------------------------------------------------

def run_sequence(
    inputs: List[Path], output: Path, *,
    tmp_dir: Path | None, ref_opening_n: int,
    max_stat_frames: int | None, join_tol_l: float,
    max_attempts: int, crf: int, preset: str,
    keep_temp: bool, opening_lift_scope: OpeningLiftScope,
    use_static_stats: bool = True,
    skip_detrend: bool = False,
    smooth_window: int = 31, max_correction: float = 20.0,
) -> None:
    if len(inputs) < 2:
        raise ValueError("need at least two input clips for sequence mode")
    ref = inputs[0]
    w, h, _, _ = _read_video_meta(ref)
    for p in inputs[1:]:
        w2, h2, _, _ = _read_video_meta(p)
        if (w, h) != (w2, h2):
            raise ValueError(f"resolution mismatch: {ref} vs {p}")

    cleanup_tmp = tmp_dir is None
    if tmp_dir is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="seqcolor_"))
    else:
        tmp_dir = tmp_dir.expanduser().resolve()
        tmp_dir.mkdir(parents=True, exist_ok=True)

    boundary_extra: Dict[int, float] = {i: 0.0 for i in range(len(inputs))}
    success = False

    try:
        for attempt in range(max_attempts):
            parts: List[Path] = []
            prev_last_l: float | None = None
            for idx, clip in enumerate(inputs):
                out_part = tmp_dir / f"part_{idx:03d}.mp4"
                b_target = prev_last_l if idx > 0 else None
                extra = boundary_extra[idx]
                logger.info("Encode part %d/%d %s boundary_target=%s extra=%+.4f (attempt %d)",
                            idx + 1, len(inputs), clip.name, b_target, extra, attempt)
                match_videos(
                    ref, clip, out_part,
                    stat_mode="global", max_stat_frames=max_stat_frames,
                    ref_lab_scope="opening", ref_opening_n=ref_opening_n,
                    boundary_target_mean_l=b_target, boundary_l_shift_extra=extra,
                    crf=crf, preset=preset,
                    opening_lift_scope=opening_lift_scope,
                    use_static_stats=use_static_stats,
                )
                parts.append(out_part)
                prev_last_l = decode_frame_mean_l(out_part, -1)

            ok, msgs = validate_parts(parts, join_tol_l=join_tol_l,
                                      check_darkening=True, strict_opening=False)
            for m in msgs:
                (logger.info if ok else logger.warning)("%s", m)

            if ok:
                success = True
                logger.info("validation OK (attempt %d)", attempt)
                concat_ffmpeg(parts, output, crf, preset)
                if not skip_detrend:
                    pre = output.with_suffix(output.suffix + ".pre_detrend.mp4")
                    shutil.move(str(output), str(pre))
                    detrend_crf = max(4, crf - 8)
                    try:
                        detrend_video(pre, output, crf=detrend_crf, preset=preset,
                                      smooth_window=smooth_window,
                                      max_correction=max_correction)
                    except Exception as e:
                        logger.error("Detrend failed (%s); using concat-only", e)
                        if output.exists():
                            output.unlink(missing_ok=True)
                        shutil.copy2(pre, output)
                        raise
                    finally:
                        pre.unlink(missing_ok=True)
                logger.info("Wrote %s", output)
                break

            for i in range(len(parts) - 1):
                l_last = decode_frame_mean_l(parts[i], -1)
                l_first = decode_frame_mean_l(parts[i + 1], 0)
                gap = l_last - l_first
                if abs(gap) > join_tol_l:
                    boundary_extra[i + 1] += gap
                    logger.info("Boundary correction clip %d: %+f (cum %+f)",
                                i + 1, gap, boundary_extra[i + 1])

        if not success:
            raise RuntimeError(f"validation failed after {max_attempts} attempts")
    finally:
        if cleanup_tmp and not keep_temp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Video colour stabilisation — single video or multi-clip sequence.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("inputs", type=Path, nargs="+",
                    help="One video (single mode) or multiple clips (sequence mode)")
    ap.add_argument("--glob", dest="glob_pat", default=None, metavar="PAT",
                    help="Glob pattern (e.g. 'clip*.mp4'); sorted naturally")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .mp4")

    # Common
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", type=str, default="medium")
    ap.add_argument("--smooth-window", type=int, default=31,
                    help="Detrend smoothing window (frames; larger=smoother)")
    ap.add_argument("--max-correction", type=float, default=20.0,
                    help="Max per-frame BGR correction magnitude")
    ap.add_argument("-v", "--verbose", action="store_true")

    # Single-video options
    single = ap.add_argument_group("single-video options")
    single.add_argument("--ref-image", type=Path, default=None, metavar="IMG",
                        help="Reference image (PNG/JPG) to match overall brightness/colour")

    # Sequence options
    seq = ap.add_argument_group("sequence options (2+ clips)")
    seq.add_argument("--ref-opening-n", type=int, default=3)
    seq.add_argument("--max-stat-frames", type=int, default=0,
                     help="Per-clip stats sampling (0=all frames)")
    seq.add_argument("--join-tol-l", type=float, default=1.35)
    seq.add_argument("--max-attempts", type=int, default=6)
    seq.add_argument("--opening-lift-scope", choices=("window", "full"),
                     default="full", metavar="SCOPE")
    seq.add_argument("--no-static-stats", action="store_true")
    seq.add_argument("--skip-detrend", action="store_true")
    seq.add_argument("--keep-temp", action="store_true")
    seq.add_argument("--tmp", type=Path, default=None)

    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")

    if args.glob_pat:
        inputs = natural_sort_paths(list(Path.cwd().glob(args.glob_pat)))
    else:
        inputs = [p.expanduser().resolve() for p in args.inputs]

    if not inputs:
        ap.error("no inputs")
        return 1
    for p in inputs:
        if not p.is_file():
            logger.error("not a file: %s", p)
            return 1

    out = args.output.expanduser().resolve()

    try:
        if len(inputs) == 1:
            # Single-video mode
            run_single(
                inputs[0], out,
                ref_image=args.ref_image,
                crf=args.crf, preset=args.preset,
                smooth_window=args.smooth_window,
                max_correction=args.max_correction,
            )
        else:
            # Sequence mode
            max_stat = None if args.max_stat_frames <= 0 else args.max_stat_frames
            run_sequence(
                inputs, out,
                tmp_dir=args.tmp,
                ref_opening_n=args.ref_opening_n,
                max_stat_frames=max_stat,
                join_tol_l=args.join_tol_l,
                max_attempts=args.max_attempts,
                crf=args.crf, preset=args.preset,
                keep_temp=args.keep_temp,
                opening_lift_scope=args.opening_lift_scope,
                use_static_stats=not args.no_static_stats,
                skip_detrend=args.skip_detrend,
                smooth_window=args.smooth_window,
                max_correction=args.max_correction,
            )
    except Exception as e:
        logger.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
