#!/usr/bin/env python3
"""
Video colour stabilisation library.

Core functions:

* ``match_videos``  — Transfer LAB colour statistics from a reference clip to
  a source clip (mean/std matching).  Handles opening-brightness neutralisation,
  boundary-L continuity between clips, and optional a/b startup correction.

* ``detrend_video`` — Two-pass temporal stabiliser: measure per-frame
  static-region BGR mean, compute smoothed corrections, then re-encode with
  corrections applied in BGR space.  Optionally shifts the global mean toward
  an external reference (e.g. a PNG first-frame).

Requires: numpy, opencv-python(-headless), ffmpeg in PATH.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import cv2
import numpy as np

OpeningLiftScope = Literal["window", "full"]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Video metadata
# ---------------------------------------------------------------------------

def _read_video_meta(path: Path) -> Tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, fps, n


# ---------------------------------------------------------------------------
# Frame-level helpers
# ---------------------------------------------------------------------------

def _gray_for_motion(bgr: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)


def _static_mask(prev_gray: np.ndarray, gray: np.ndarray, thresh: int) -> np.ndarray:
    d = cv2.absdiff(prev_gray, gray)
    m = (d < thresh).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, k) > 0


def _masked_mean_lab(lab: np.ndarray, mask: np.ndarray, step: int = 4) -> np.ndarray | None:
    lab_s = lab[::step, ::step]
    m_s = mask[::step, ::step]
    if not np.any(m_s):
        return None
    return lab_s[m_s].astype(np.float32).mean(axis=0)


def _fullframe_mean_lab(lab: np.ndarray, step: int = 4) -> np.ndarray:
    return lab[::step, ::step].astype(np.float32).reshape(-1, 3).mean(axis=0)


def _masked_mean_bgr(bgr: np.ndarray, mask: np.ndarray, step: int = 4) -> np.ndarray | None:
    s = bgr[::step, ::step]
    m = mask[::step, ::step]
    if not np.any(m):
        return None
    return s[m].astype(np.float32).mean(axis=0)


def _fullframe_mean_bgr(bgr: np.ndarray, step: int = 4) -> np.ndarray:
    return bgr[::step, ::step].astype(np.float32).reshape(-1, 3).mean(axis=0)


def _lab_transfer_frame(
    lab: np.ndarray, mean_src: np.ndarray, std_src: np.ndarray,
    mean_ref: np.ndarray, std_ref: np.ndarray, eps: float,
) -> np.ndarray:
    out = (lab - mean_src) * (std_ref / (std_src + eps)) + mean_ref
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Temporal smoothing (optional, usually off)
# ---------------------------------------------------------------------------

def _temporal_smooth_step(
    lab_m: np.ndarray, gray: np.ndarray, prev_gray: np.ndarray | None,
    *, motion_thresh: int, min_static_frac: float, temporal_alpha: float,
    chroma_scale: float, max_drift: float, smooth_mean: np.ndarray | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if temporal_alpha <= 0:
        return lab_m, gray, smooth_mean
    lab_f = lab_m.astype(np.float32)
    step = 4
    if prev_gray is None:
        return lab_m, gray, _fullframe_mean_lab(lab_m, step=step).copy()
    mask = _static_mask(prev_gray, gray, motion_thresh)
    mu = _masked_mean_lab(lab_m, mask, step=step)
    if mu is None or float(mask[::step, ::step].mean()) < min_static_frac:
        mu = _fullframe_mean_lab(lab_m, step=step)
    if smooth_mean is None:
        smooth_mean = mu.copy()
    beta = float(np.clip(temporal_alpha, 1e-6, 1.0))
    smooth_mean = (1.0 - beta) * smooth_mean + beta * mu
    offset = (smooth_mean - mu) * np.array([1.0, chroma_scale, chroma_scale], dtype=np.float32)
    offset = np.clip(offset, -max_drift, max_drift)
    out = np.clip(lab_f + offset, 0, 255).astype(np.uint8)
    return out, gray, smooth_mean


# ---------------------------------------------------------------------------
# LAB stats collection (static-region aware)
# ---------------------------------------------------------------------------

def _frame_indices_uniform(start: int, end: int, max_samples: int | None) -> List[int]:
    if end <= start:
        return []
    span = end - start
    if max_samples is None or max_samples >= span:
        return list(range(start, end))
    pos = np.linspace(start, end - 1, num=max_samples)
    return sorted({int(round(float(p))) for p in pos})


def _collect_static_lab_stats(
    path: Path, max_stat_frames: int | None,
    start_frame: int = 0, end_frame: int | None = None,
    motion_thresh: int = 9, min_static_frac: float = 0.04, pixel_step: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    if end_frame is None:
        end_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_set = set(_frame_indices_uniform(start_frame, end_frame, max_stat_frames))
    pixels: list[np.ndarray] = []
    prev_gray: np.ndarray | None = None
    buf_lab: np.ndarray | None = None
    buf_gray: np.ndarray | None = None

    for idx in range(end_frame):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        gray = _gray_for_motion(bgr)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if idx == 0:
            if 0 in sample_set:
                buf_lab = lab
                buf_gray = gray
            prev_gray = gray
            continue
        if idx == 1 and buf_lab is not None:
            mask0 = _static_mask(buf_gray, gray, motion_thresh)
            sub_m = mask0[::pixel_step, ::pixel_step]
            sub_l = buf_lab[::pixel_step, ::pixel_step]
            if float(sub_m.mean()) >= min_static_frac:
                pixels.append(sub_l[sub_m].reshape(-1, 3))
            else:
                pixels.append(sub_l.reshape(-1, 3))
            buf_lab = buf_gray = None
        if idx in sample_set:
            mask = _static_mask(prev_gray, gray, motion_thresh)
            sub_m = mask[::pixel_step, ::pixel_step]
            sub_l = lab[::pixel_step, ::pixel_step]
            if float(sub_m.mean()) >= min_static_frac:
                pixels.append(sub_l[sub_m].reshape(-1, 3))
            else:
                pixels.append(sub_l.reshape(-1, 3))
        prev_gray = gray
    cap.release()
    if not pixels:
        raise RuntimeError(f"No static pixels collected from {path}")
    allp = np.concatenate(pixels, axis=0)
    return allp.mean(axis=0), allp.std(axis=0)


def _collect_static_lab_stats_first_n(
    path: Path, n: int,
    motion_thresh: int = 9, min_static_frac: float = 0.04, pixel_step: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    pixels: list[np.ndarray] = []
    prev_gray: np.ndarray | None = None
    buf_lab: np.ndarray | None = None
    buf_gray: np.ndarray | None = None

    for i in range(max(2, n)):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        gray = _gray_for_motion(bgr)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if i == 0:
            buf_lab, buf_gray = lab, gray
            prev_gray = gray
            continue
        if i == 1 and buf_lab is not None:
            mask0 = _static_mask(buf_gray, gray, motion_thresh)
            sub_m = mask0[::pixel_step, ::pixel_step]
            sub_l = buf_lab[::pixel_step, ::pixel_step]
            if float(sub_m.mean()) >= min_static_frac:
                pixels.append(sub_l[sub_m].reshape(-1, 3))
            else:
                pixels.append(sub_l.reshape(-1, 3))
            buf_lab = buf_gray = None
        if i < n:
            mask = _static_mask(prev_gray, gray, motion_thresh)
            sub_m = mask[::pixel_step, ::pixel_step]
            sub_l = lab[::pixel_step, ::pixel_step]
            if float(sub_m.mean()) >= min_static_frac:
                pixels.append(sub_l[sub_m].reshape(-1, 3))
            else:
                pixels.append(sub_l.reshape(-1, 3))
        prev_gray = gray
    cap.release()
    if not pixels:
        raise RuntimeError(f"No static pixels in first {n} frames: {path}")
    allp = np.concatenate(pixels, axis=0)
    return allp.mean(axis=0), allp.std(axis=0)


# ---------------------------------------------------------------------------
# Opening neutralisation helpers
# ---------------------------------------------------------------------------

def _opening_ramp_weight(frame_i: int, max_frames: int, ramp_frames: int) -> float:
    if frame_i < 0 or frame_i >= max_frames or max_frames <= 0:
        return 0.0
    if ramp_frames <= 0:
        return 1.0
    i0 = max_frames - ramp_frames
    i1 = max_frames - 1
    if i1 <= i0 or frame_i < i0:
        return 1.0
    return float(i1 - frame_i) / float(i1 - i0)


def _stream_mean_lab_after_transfer(
    source: Path, mean_src: np.ndarray, std_src: np.ndarray,
    mean_ref: np.ndarray, std_ref: np.ndarray, eps: float,
    temporal_alpha: float, motion_thresh: int, min_static_frac: float,
    chroma_scale: float, max_drift: float,
) -> np.ndarray:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(source)
    prev_gray: np.ndarray | None = None
    smooth_mean: np.ndarray | None = None
    vals: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        gray = _gray_for_motion(bgr)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_m = _lab_transfer_frame(lab, mean_src, std_src, mean_ref, std_ref, eps)
        lab_out, prev_gray, smooth_mean = _temporal_smooth_step(
            lab_m, gray, prev_gray,
            motion_thresh=motion_thresh, min_static_frac=min_static_frac,
            temporal_alpha=temporal_alpha, chroma_scale=chroma_scale,
            max_drift=max_drift, smooth_mean=smooth_mean,
        )
        vals.append(lab_out.astype(np.float64).reshape(-1, 3).mean(axis=0))
    cap.release()
    return np.stack(vals, axis=0)


def decode_frame_mean_l(path: Path, frame_index: int) -> float:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = frame_index if frame_index >= 0 else n + frame_index
    idx = max(0, min(n - 1, idx))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Cannot read frame {idx} of {path}")
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float64).mean())


# ---------------------------------------------------------------------------
# ffmpeg pipe encoder
# ---------------------------------------------------------------------------

def _run_ffmpeg_pipe(
    w: int, h: int, fps: float, audio_src: Path, out_path: Path,
    crf: int, preset: str, all_intra: bool = False, pix_fmt: str = "yuv420p",
) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-i", str(audio_src),
        "-map", "0:v:0", "-map", "1:a:0?", "-shortest",
        "-c:v", "libx264", "-pix_fmt", pix_fmt, "-tune", "film",
        "-crf", str(crf), "-preset", preset, "-c:a", "copy",
    ]
    if all_intra:
        cmd += ["-g", "1", "-keyint_min", "1", "-bf", "0",
                "-x264-params", "scenecut=0"]
    cmd.append(str(out_path))
    return subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


# ---------------------------------------------------------------------------
# match_videos — per-clip LAB colour transfer
# ---------------------------------------------------------------------------

def match_videos(
    reference: Path, source: Path, output: Path, *,
    stat_mode: Literal["global", "splice"] = "global",
    max_stat_frames: int | None = 400,
    boundary_seconds: float | None = None,
    eps: float = 1e-3, crf: int = 18, preset: str = "medium",
    temporal_alpha: float = 0.0, motion_thresh: int = 9,
    min_static_frac: float = 0.04, chroma_scale: float = 0.35,
    max_drift: float = 8.0,
    ref_lab_scope: Literal["full", "opening"] = "full",
    ref_opening_n: int = 3,
    boundary_target_mean_l: Optional[float] = None,
    boundary_l_shift_extra: float = 0.0,
    opening_neutralize: bool = True,
    opening_max_frames: int = 200, opening_baseline_last: int = 0,
    opening_segment_start: int = 3, opening_segment_end: int = 22,
    opening_dip_gate: float = 0.32,
    opening_gradual_start: int = 4, opening_gradual_end: int = 18,
    opening_gradual_gate: float = 0.26,
    opening_ramp_frames: int = 64, opening_max_lift: float = 34.0,
    opening_lift_scope: OpeningLiftScope = "window",
    use_static_stats: bool = True,
) -> None:
    w_r, h_r, _, _ = _read_video_meta(reference)
    w_s, h_s, fps_s, n_src = _read_video_meta(source)
    if (w_r, h_r) != (w_s, h_s):
        raise ValueError(f"Resolution mismatch: ref {w_r}x{h_r} vs source {w_s}x{h_s}")
    w, h, fps = w_s, h_s, fps_s

    skw = dict(motion_thresh=motion_thresh, min_static_frac=min_static_frac)

    def _coll(p, msf, **kw):
        return (_collect_static_lab_stats(p, msf, **kw, **skw)
                if use_static_stats else _collect_static_lab_stats(p, msf, **kw))

    def _coll1(p, n_):
        return (_collect_static_lab_stats_first_n(p, n_, **skw)
                if use_static_stats else _collect_static_lab_stats_first_n(p, n_))

    # Collect LAB statistics
    if stat_mode == "splice":
        if not boundary_seconds or boundary_seconds <= 0:
            raise ValueError("stat_mode=splice requires boundary_seconds > 0")
        _, _, fps_r, n_ref = _read_video_meta(reference)
        mean_ref, std_ref = _coll(reference, max_stat_frames,
                                  start_frame=max(0, n_ref - int(fps_r * boundary_seconds)),
                                  end_frame=n_ref)
        mean_src, std_src = _coll(source, max_stat_frames,
                                  start_frame=0, end_frame=int(fps_s * boundary_seconds))
    else:
        if ref_lab_scope == "opening":
            mean_ref, std_ref = _coll1(reference, max(1, ref_opening_n))
        else:
            mean_ref, std_ref = _coll(reference, max_stat_frames)
        mean_src, std_src = _coll(source, max_stat_frames)

    logger.info("LAB mean ref %s std ref %s", mean_ref, std_ref)
    logger.info("LAB mean src %s std src %s", mean_src, std_src)

    # Opening neutralise detection
    apply_opening = False
    baseline_L = 0.0
    omf = max(0, min(opening_max_frames, n_src))
    opening_ab_corrections: np.ndarray | None = None

    if opening_neutralize and omf > 0:
        lab_track = _stream_mean_lab_after_transfer(
            source, mean_src, std_src, mean_ref, std_ref, eps,
            temporal_alpha, motion_thresh, min_static_frac, chroma_scale, max_drift,
        )
        mean_l_track = lab_track[:, 0]
        kb = min(max(opening_baseline_last, 0), len(mean_l_track) - 1)
        baseline_L = float(mean_l_track[:kb + 1].mean())

        def _dip(ml):
            n_ = len(ml)
            se = min(opening_segment_end, n_ - 1)
            ss = min(max(opening_segment_start, 0), se)
            bl = min(max(opening_baseline_last, 0), n_ - 1)
            return float(ml[:bl + 1].mean()) - float(ml[ss:se + 1].mean())

        def _grad(ml):
            n_ = len(ml)
            gs = min(max(opening_gradual_start, 0), n_ - 1)
            ge = min(max(opening_gradual_end, gs), n_ - 1)
            return float(ml[0]) - float(ml[gs:ge + 1].mean())

        dip = _dip(mean_l_track)
        gradual = _grad(mean_l_track)
        apply_opening = dip >= opening_dip_gate or gradual >= opening_gradual_gate
        if apply_opening:
            omf = n_src if opening_lift_scope == "full" else omf
            logger.info("Opening L neutralize: dip=%.3f gradual=%.3f baseline_L=%.3f frames=%d scope=%s",
                        dip, gradual, baseline_L, omf, opening_lift_scope)

            # a/b startup correction
            ab_start = min(8, len(lab_track) // 4)
            ab_stable_s = max(ab_start, 10)
            ab_stable_e = min(ab_stable_s + 20, len(lab_track))
            if ab_start >= 2 and ab_stable_e > ab_stable_s + 2:
                stable_ab = lab_track[ab_stable_s:ab_stable_e, 1:3].mean(axis=0)
                opening_ab_corrections = np.zeros((ab_start, 2), dtype=np.float64)
                for i in range(ab_start):
                    fade = 1.0 - (i / ab_start)
                    opening_ab_corrections[i, 0] = (stable_ab[0] - lab_track[i, 1]) * fade
                    opening_ab_corrections[i, 1] = (stable_ab[1] - lab_track[i, 2]) * fade
                if np.max(np.abs(opening_ab_corrections)) > 0.05:
                    logger.info("Opening a/b neutralize: %d frames", ab_start)
                else:
                    opening_ab_corrections = None

    # Boundary L shift
    boundary_l_shift = 0.0
    if boundary_target_mean_l is not None:
        cap0 = cv2.VideoCapture(str(source))
        ok0, bgr0 = cap0.read()
        cap0.release()
        if not ok0 or bgr0 is None:
            raise RuntimeError(f"Cannot read frame 0 of {source}")
        # Simulate processing chain on frame 0
        lab0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab0_m = _lab_transfer_frame(lab0, mean_src, std_src, mean_ref, std_ref, eps)
        lab0_f = lab0_m.astype(np.float32)
        if apply_opening:
            m_ = float(lab0_f[:, :, 0].mean())
            c_ = (baseline_L - m_) * _opening_ramp_weight(0, omf, opening_ramp_frames)
            if opening_max_lift > 0:
                c_ = float(np.clip(c_, -opening_max_lift, opening_max_lift))
            lab0_f[:, :, 0] += c_
        m0 = float(lab0_f[:, :, 0].mean())
        boundary_l_shift = float(boundary_target_mean_l - m0) + float(boundary_l_shift_extra)
        logger.info("Boundary L shift: %+f (target %.4f, pre-shift %.4f, extra %+f)",
                    boundary_l_shift, boundary_target_mean_l, m0, boundary_l_shift_extra)

    # Encode
    proc = _run_ffmpeg_pipe(w, h, fps, source, output, crf, preset)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(source)
    frame_i = 0
    prev_gray: np.ndarray | None = None
    smooth_mean: np.ndarray | None = None
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            gray = _gray_for_motion(bgr)
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_m = _lab_transfer_frame(lab, mean_src, std_src, mean_ref, std_ref, eps)
            lab_out, prev_gray, smooth_mean = _temporal_smooth_step(
                lab_m, gray, prev_gray,
                motion_thresh=motion_thresh, min_static_frac=min_static_frac,
                temporal_alpha=temporal_alpha, chroma_scale=chroma_scale,
                max_drift=max_drift, smooth_mean=smooth_mean,
            )
            lab_f = lab_out.astype(np.float32)
            if apply_opening:
                m_ = float(lab_f[:, :, 0].mean())
                c_ = (baseline_L - m_) * _opening_ramp_weight(frame_i, omf, opening_ramp_frames)
                if opening_max_lift > 0:
                    c_ = float(np.clip(c_, -opening_max_lift, opening_max_lift))
                lab_f[:, :, 0] += c_
            if boundary_l_shift != 0.0:
                lab_f[:, :, 0] += boundary_l_shift
            if opening_ab_corrections is not None and frame_i < len(opening_ab_corrections):
                lab_f[:, :, 1] += opening_ab_corrections[frame_i, 0]
                lab_f[:, :, 2] += opening_ab_corrections[frame_i, 1]
            out_bgr = cv2.cvtColor(np.clip(lab_f, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
            assert proc.stdin is not None
            proc.stdin.write(out_bgr.tobytes())
            frame_i += 1
            if frame_i % 100 == 0:
                logger.info("Wrote %d frames", frame_i)
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        err = proc.wait()
        if err != 0:
            raise RuntimeError(f"ffmpeg failed ({err}): "
                               f"{proc.stderr.read().decode(errors='replace') if proc.stderr else ''}")
    logger.info("Done: %d frames -> %s", frame_i, output)


# ---------------------------------------------------------------------------
# Temporal detrend
# ---------------------------------------------------------------------------

def measure_static_mean_series(
    path: Path, *, motion_thresh: int = 9,
    min_static_frac: float = 0.04, pixel_step: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-frame mean LAB and BGR on static pixels. Returns (lab, bgr) each (N,3)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    lab_r: list[np.ndarray] = []
    bgr_r: list[np.ndarray] = []
    prev_gray: np.ndarray | None = None
    buf0: np.ndarray | None = None
    buf0g: np.ndarray | None = None

    def _m(frame_bgr, mask):
        lab_f = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        frac = float(mask[::pixel_step, ::pixel_step].mean())
        ml = _masked_mean_lab(lab_f, mask, step=pixel_step)
        mb = _masked_mean_bgr(frame_bgr, mask, step=pixel_step)
        if ml is None or frac < min_static_frac:
            ml = _fullframe_mean_lab(lab_f, step=pixel_step)
            mb = _fullframe_mean_bgr(frame_bgr, step=pixel_step)
        lab_r.append(ml)
        bgr_r.append(mb)

    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        gray = _gray_for_motion(bgr)
        if prev_gray is None:
            buf0, buf0g = bgr, gray
            prev_gray = gray
            continue
        if buf0 is not None:
            _m(buf0, _static_mask(buf0g, gray, motion_thresh))
            buf0 = buf0g = None
        _m(bgr, _static_mask(prev_gray, gray, motion_thresh))
        prev_gray = gray
    cap.release()
    if not lab_r and buf0 is not None:
        lab_r.append(_fullframe_mean_lab(cv2.cvtColor(buf0, cv2.COLOR_BGR2LAB), step=pixel_step))
        bgr_r.append(_fullframe_mean_bgr(buf0, step=pixel_step))
    if not lab_r:
        raise RuntimeError(f"No frames in {path}")
    return np.stack(lab_r), np.stack(bgr_r)


def fit_lab_trend(series: np.ndarray) -> np.ndarray:
    n = len(series)
    if n < 2:
        return np.zeros(3, dtype=np.float64)
    t = np.arange(n, dtype=np.float64)
    return np.array([np.polyfit(t, series[:, c].astype(np.float64), 1)[0] for c in range(3)])


def _smooth_series(series: np.ndarray, window: int) -> np.ndarray:
    n = len(series)
    if n < 2 or window < 2:
        return series.copy()
    half = window // 2
    out = np.empty_like(series)
    for i in range(n):
        out[i] = series[max(0, i - half):min(n, i + half + 1)].mean(axis=0)
    return out


def _compute_corrections(
    series: np.ndarray, *, smooth_window: int = 31,
    max_correction: float = 20.0, startup_blend: int = 15,
) -> np.ndarray:
    target = series.mean(axis=0)
    raw = target - series
    n = len(raw)
    # Median filter (kernel 5)
    med = raw.copy()
    if n >= 5:
        for i in range(2, n - 2):
            for c in range(3):
                med[i, c] = np.median(raw[i - 2:i + 3, c])
    # Moving average
    smoothed = _smooth_series(med, smooth_window)
    # Startup blend: per-frame at start → smoothed
    corrections = smoothed.copy()
    sb = min(startup_blend, n)
    for i in range(sb):
        t = (i / sb) ** 2
        corrections[i] = med[i] * (1 - t) + smoothed[i] * t
    return np.clip(corrections, -max_correction, max_correction)


def detrend_video(
    in_path: Path, out_path: Path, *,
    crf: int = 18, preset: str = "medium",
    motion_thresh: int = 9, min_static_frac: float = 0.04,
    target_mean_bgr: np.ndarray | None = None,
    max_correction: float = 20.0, smooth_window: int = 31,
) -> None:
    """Two-pass temporal detrend with optional global colour shift."""
    logger.info("Detrend pass 1: measuring static-region series …")
    lab_series, bgr_series = measure_static_mean_series(
        in_path, motion_thresh=motion_thresh, min_static_frac=min_static_frac)
    n = len(lab_series)
    w, h, fps, _ = _read_video_meta(in_path)
    slope = fit_lab_trend(lab_series)
    logger.info("Detrend: %d frames, drift L=%.2f a=%.2f b=%.2f",
                n, slope[0] * n, slope[1] * n, slope[2] * n)

    startup = min(int(fps * 1.0), n // 4)
    bgr_corr = _compute_corrections(bgr_series, smooth_window=smooth_window,
                                     max_correction=max_correction, startup_blend=startup)

    # Global colour shift toward external target
    if target_mean_bgr is not None:
        offset = target_mean_bgr.astype(np.float64) - bgr_series.mean(axis=0)
        bgr_corr += offset
        bgr_corr = np.clip(bgr_corr, -max_correction * 2, max_correction * 2)
        logger.info("Global colour shift: ΔB=%+.1f ΔG=%+.1f ΔR=%+.1f",
                    offset[0], offset[1], offset[2])

    if np.max(np.abs(bgr_corr)) < 0.05:
        logger.info("Detrend: corrections negligible, copying through")
        shutil.copyfile(in_path, out_path)
        return

    # Startup colour fix: ensure first 0.5s matches stable region
    blend_n = min(int(fps * 0.5), n // 4)
    ref_s, ref_e = blend_n, min(blend_n + 16, n)
    startup_extra: np.ndarray | None = None
    if blend_n >= 2 and ref_e > ref_s:
        corrected = bgr_series + bgr_corr
        ref_mean = corrected[ref_s:ref_e].mean(axis=0)
        startup_extra = np.zeros((blend_n, 3), dtype=np.float32)
        for i in range(blend_n):
            fade = 1.0 - (i / blend_n)
            startup_extra[i] = (ref_mean - bgr_series[i] - bgr_corr[i]) * fade

    logger.info("BGR corrections: max B=%.1f G=%.1f R=%.1f (window=%d)",
                np.max(np.abs(bgr_corr[:, 0])), np.max(np.abs(bgr_corr[:, 1])),
                np.max(np.abs(bgr_corr[:, 2])), smooth_window)

    # Pass 2: encode with corrections
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = _run_ffmpeg_pipe(w, h, fps, in_path, out_path, crf, preset,
                            all_intra=True, pix_fmt="yuv444p")
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise FileNotFoundError(in_path)
    fi = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            c = bgr_corr[min(fi, n - 1)]
            out = bgr.astype(np.float32) + c.reshape(1, 1, 3)
            if startup_extra is not None and fi < blend_n:
                out += startup_extra[fi].reshape(1, 1, 3)
            proc.stdin.write(np.clip(out, 0, 255).astype(np.uint8).tobytes())
            fi += 1
            if fi % 100 == 0:
                logger.info("Detrend pass 2: %d / %d frames", fi, n)
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        err = proc.wait()
        if err != 0:
            raise RuntimeError(f"ffmpeg detrend failed ({err}): "
                               f"{proc.stderr.read().decode(errors='replace') if proc.stderr else ''}")
    logger.info("Detrend done: %d frames -> %s", fi, out_path)
