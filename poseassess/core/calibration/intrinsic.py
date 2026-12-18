"""Intrinsic camera calibration from checkerboard frames.

For each camera we detect the checkerboard in a set of still frames (extracted
from the intrinsic calibration clip at various board angles) and run
`cv2.calibrateCamera` to recover the intrinsic matrix K and distortion coeffs.

Board convention matches Pose2Sim's Config: `corners_nb = [rows, cols]` counts
the *inner* corners. OpenCV's patternSize is (cols, rows), handled here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np


ProgressFn = Callable[[str], None]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class IntrinsicResult:
    camera_index: int
    K: np.ndarray            # 3x3
    dist: np.ndarray         # 1x5
    image_size: tuple[int, int]   # (width, height)
    rms_error: float
    frames_used: int
    frames_total: int
    # Stability check (k-fold): mean reprojection error on held-out views and the
    # relative spread of fx between folds; `warnings` lists reasons to re-shoot.
    cv_error_px: float = float("nan")
    fx_spread: float = float("nan")
    warnings: list = field(default_factory=list)
    model: str = "default"   # "default" (OpenCV k1,k2,p1,p2,k3) or "fixed_aspect" (fallback)


def _object_points(corners_nb: Sequence[int], square_size: float) -> np.ndarray:
    """3D coordinates of the board corners in board frame (z=0), millimetres."""
    rows, cols = int(corners_nb[0]), int(corners_nb[1])
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size)
    return objp


# Fallback model, tried only when the default solve is unstable: fx = fy (square pixels,
# true for webcams), which removes the fx/fy-vs-distortion trade-off that makes the
# default model diverge on wide lenses with few strongly tilted views.
def _fallback_flags():
    import cv2
    return cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_USE_INTRINSIC_GUESS


def _solve(obj_points, img_points, image_size, flags: int = 0):
    import cv2
    if flags:
        w, h = image_size
        K0 = np.array([[0.7 * w, 0, w / 2 - 0.5], [0, 0.7 * w, h / 2 - 0.5], [0, 0, 1]], float)
        return cv2.calibrateCamera(obj_points, img_points, image_size, K0, None, flags=flags)
    return cv2.calibrateCamera(obj_points, img_points, image_size, None, None)


def stability_check(obj_points, img_points, image_size, K, folds: int = 4, flags: int = 0):
    """k-fold check of an intrinsic solution (same `calibrateCamera` call as the main
    solve, on subsets of the views). Returns (mean held-out reprojection px, relative fx
    spread between folds); NaN with fewer than 8 views."""
    import cv2
    n = len(obj_points)
    if n < 8:
        return float("nan"), float("nan")
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    errs, fxs = [], []
    for k in range(folds):
        test = set(order[k::folds].tolist())
        tr = [i for i in range(n) if i not in test]
        try:
            _r, Kf, df, _rv, _tv = _solve([obj_points[i] for i in tr],
                                          [img_points[i] for i in tr], image_size, flags)
        except cv2.error:
            continue
        fxs.append(float(Kf[0, 0]))
        for i in test:
            ok, rv, tv = cv2.solvePnP(obj_points[i], img_points[i], Kf, df)
            if not ok:
                continue
            pr, _ = cv2.projectPoints(obj_points[i], rv, tv, Kf, df)
            errs.append(float(np.linalg.norm(pr.reshape(-1, 2)
                                             - img_points[i].reshape(-1, 2), axis=1).mean()))
    if not fxs:
        return float("nan"), float("nan")
    spread = (max(fxs) - min(fxs)) / float(K[0, 0]) if K[0, 0] else float("nan")
    return (float(np.mean(errs)) if errs else float("nan")), float(spread)


def _detect_views(images, board, corners_nb, square_size, camera_index, progress):
    """(obj_points, img_points, image_size, rejected) for every usable image."""
    import cv2
    from . import charuco as ch

    rows, cols = int(corners_nb[0]), int(corners_nb[1])
    pattern = (cols, rows)
    objp = _object_points(corners_nb, square_size)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    use_charuco = board is not None and getattr(board, "is_charuco", False)
    obj_points, img_points = [], []
    image_size = None
    rejected = 0
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])  # (w, h)
        elif (gray.shape[1], gray.shape[0]) != image_size:
            if progress:
                progress(f"cam{camera_index:02d}: {p.name} has a different size, skipped")
            continue
        if use_charuco:
            det = ch.detect_charuco(gray, board)
            if not det.ok or not ch.spread_ok(det.points):
                rejected += 1
                if progress:
                    n = 0 if det.ids is None else len(det.ids)
                    progress(f"cam{camera_index:02d}: {p.name}: {n} ChArUco corners, not used")
                continue
            obj_points.append(ch.board_points(board, det.ids).astype(np.float32))
            img_points.append(det.points.reshape(-1, 1, 2).astype(np.float32))
            if progress:
                progress(f"cam{camera_index:02d}: {len(det.ids)}/{det.n_total} ChArUco corners "
                         f"in {p.name} ({len(obj_points)} usable)")
            continue
        found, corners = cv2.findChessboardCorners(
            gray, pattern,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if not found:
            if progress:
                progress(f"cam{camera_index:02d}: no board in {p.name}")
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners)
        if progress:
            progress(f"cam{camera_index:02d}: board found in {p.name} "
                     f"({len(obj_points)} usable)")
    return obj_points, img_points, image_size, rejected


def _check_board(images, board, camera_index: int) -> None:
    """RuntimeError when the views show another board than the settings (a ChArUco board
    with the board type on Checkerboard, other columns x rows, ...): its corners would get
    the wrong ids or the plain grid would be fitted onto squares and markers."""
    import cv2
    from .charuco import board_mismatch

    picks = [images[int(k)] for k in np.unique(np.linspace(0, len(images) - 1,
                                                           num=min(8, len(images))).astype(int))]
    wrong = board_mismatch((cv2.imread(str(p)) for p in picks), board, max_frames=len(picks))
    if wrong:
        raise RuntimeError(f"cam{camera_index:02d}: {wrong}")


def calibrate_intrinsic_camera(
    frames_dir: Path,
    corners_nb: Sequence[int],
    square_size: float,
    camera_index: int = 1,
    progress: Optional[ProgressFn] = None,
    board=None,
) -> IntrinsicResult:
    """Calibrate one camera from all checkerboard images in `frames_dir`.

    `board`: the project's `CheckerboardConfig`; with ``board_type = "charuco"`` the
    ChArUco corners are used (partial views allowed; views with too few or collinear
    corners are skipped). The solve itself (`cv2.calibrateCamera`, default model) is the
    same for both board types. A k-fold stability check adds `warnings` when the result
    looks unreliable (re-shoot the intrinsic video)."""
    import cv2

    frames_dir = Path(frames_dir)
    images = sorted(
        p for p in frames_dir.iterdir()
        if p.suffix.lower() in IMG_EXTS
    )
    if not images:
        raise FileNotFoundError(f"no calibration images in {frames_dir}")
    _check_board(images, board, camera_index)

    obj_points, img_points, image_size, _rej = _detect_views(
        images, board, corners_nb, square_size, camera_index, progress)

    if len(obj_points) < 3:
        raise RuntimeError(
            f"cam{camera_index:02d}: only {len(obj_points)} usable frames "
            f"(need >=3). Check board size / image quality."
        )

    rms, K, dist, _rvecs, _tvecs = _solve(obj_points, img_points, image_size)
    cv_err, spread = stability_check(obj_points, img_points, image_size, K)
    model = "default"
    if np.isfinite(spread) and spread > 0.05:
        # default model unstable: try fx = fy and keep it if it is clearly better
        try:
            fl = _fallback_flags()
            rms2, K2, dist2, _r2, _t2 = _solve(obj_points, img_points, image_size, fl)
            cv2_err, spread2 = stability_check(obj_points, img_points, image_size, K2, flags=fl)
            if progress:
                progress(f"cam{camera_index:02d}: default model unstable (fx spread "
                         f"{spread * 100:.0f}%); fx=fy model: RMS {rms2:.3f}px, held-out "
                         f"{cv2_err:.2f}px, fx spread {spread2 * 100:.1f}%")
            if np.isfinite(spread2) and spread2 < 0.5 * spread and (
                    not np.isfinite(cv_err) or cv2_err <= cv_err * 1.1):
                rms, K, dist, cv_err, spread = rms2, K2, dist2, cv2_err, spread2
                model = "fixed_aspect"
        except cv2.error:
            pass
    warnings = []
    if len(obj_points) < 10:
        warnings.append(f"only {len(obj_points)} usable views (15-30 recommended)")
    if np.isfinite(spread) and spread > 0.05:
        warnings.append(f"focal length changes {spread * 100:.0f}% between subsets of the "
                        f"views - not reliable: re-shoot with the board closer, tilted "
                        f"30-45 deg, covering the corners of the image")
    if np.isfinite(cv_err) and cv_err > 2.0:
        warnings.append(f"held-out reprojection error {cv_err:.1f} px")
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if not (0.25 * image_size[0] < cx < 0.75 * image_size[0]
            and 0.25 * image_size[1] < cy < 0.75 * image_size[1]):
        warnings.append(f"principal point ({cx:.0f}, {cy:.0f}) far from the image centre")
    if progress:
        progress(f"cam{camera_index:02d}: model {model}, stability: held-out {cv_err:.2f}px, fx spread "
                 f"{spread * 100:.1f}%" + ("" if not warnings else
                                         "  [WARNING] " + "; ".join(warnings)))
    return IntrinsicResult(
        camera_index=camera_index,
        K=np.asarray(K, dtype=np.float64),
        dist=np.asarray(dist, dtype=np.float64).reshape(1, -1),
        image_size=image_size,
        rms_error=float(rms),
        frames_used=len(obj_points),
        frames_total=len(images),
        cv_error_px=cv_err,
        fx_spread=spread,
        warnings=warnings,
        model=model,
    )
