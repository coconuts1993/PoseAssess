"""High-level calibration driver for a whole project.

Ties the per-camera intrinsic + extrinsic steps together and produces the
Pose2Sim `Calib.toml`. Also provides `extract_frames_from_video`, the headless
replacement for the Blender add-on's "extract frames from the calibration clip"
step (used both for intrinsic frame selection and to grab the single extrinsic
frame per camera).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from .intrinsic import calibrate_intrinsic_camera, IntrinsicResult
from .extrinsic import (
    calibrate_extrinsic_camera, ExtrinsicResult, load_clicked_points,
    save_clicked_points, align_extrinsics, load_clicked_ids, charuco_extrinsics,
)
from .write_yml import write_intri_yml, write_extri_yml, convert_yml_to_toml

ProgressFn = Callable[[str], None]


def extract_frames_from_video(
    video_path: Path,
    out_dir: Path,
    frames: Optional[Sequence[int]] = None,
    every_n: Optional[int] = None,
    prefix: str = "",
    ext: str = "jpg",
) -> list[Path]:
    """Save selected frames of a video as images.

    Provide either explicit `frames` (0-based indices) or `every_n` to sample
    one frame every N. With neither, saves only the first frame (index 0) —
    handy for grabbing the single extrinsic reference frame.
    """
    import cv2

    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frames is not None:
        wanted = sorted(set(int(f) for f in frames))
    elif every_n is not None and every_n > 0:
        wanted = list(range(0, total, every_n))
    else:
        wanted = [0]

    saved: list[Path] = []
    for idx in wanted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            continue
        name = f"{prefix}{idx:06d}.{ext}"
        out_file = out_dir / name
        cv2.imwrite(str(out_file), img)
        saved.append(out_file)
    cap.release()
    return saved


def auto_extract_intrinsic_frames(
    video_path: Path,
    out_dir: Path,
    corners_nb,
    max_frames: int = 20,
    step: int = 15,
    min_center_dist_frac: float = 0.08,
    progress: Optional[ProgressFn] = None,
    board=None,
) -> list[Path]:
    """Scan a video and save well-spread frames where the checkerboard is found.

    Keeps a frame only if its board centre is at least `min_center_dist_frac` of
    the image diagonal away from every already-kept frame's board centre, so the
    intrinsic set covers varied board positions instead of near-duplicates.

    Returns the list of saved image paths.
    """
    import cv2
    import numpy as np

    video_path, out_dir = Path(video_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, cols = int(corners_nb[0]), int(corners_nb[1])
    pattern = (cols, rows)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    diag = (w ** 2 + h ** 2) ** 0.5
    min_dist = min_center_dist_frac * diag

    # the board in the video must be the configured one, else the saved views (and the
    # intrinsics) would use wrong corners: look at a few frames over the whole video first
    from .charuco import board_mismatch

    def spread_frames(n=8):
        for k in np.linspace(0, max(total - 1, 0), num=min(n, max(total, 1))).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, im = cap.read()
            if ok:
                yield im

    wrong = board_mismatch(spread_frames(), board, where="Calibration board", max_frames=8)
    if wrong:
        cap.release()
        raise RuntimeError(wrong)

    kept_centers: list[np.ndarray] = []
    saved: list[Path] = []
    idx = 0
    while idx < total and len(saved) < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if board is not None and getattr(board, "is_charuco", False):
            from .charuco import detect_charuco, spread_ok
            det = detect_charuco(gray, board)
            # ChArUco: partial boards are fine, but keep views with enough spread
            found = det.ok and spread_ok(det.points) and len(det.ids) >= 0.4 * det.n_total
            corners = det.points if found else None
        else:
            found, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
        if found:
            center = corners.reshape(-1, 2).mean(axis=0)
            if all(np.linalg.norm(center - c) >= min_dist for c in kept_centers):
                out = out_dir / f"{idx:06d}.jpg"
                cv2.imwrite(str(out), img)
                saved.append(out)
                kept_centers.append(center)
                if progress:
                    progress(f"kept frame {idx} ({len(saved)}/{max_frames})")
        idx += step
    cap.release()
    if progress:
        progress(f"done: {len(saved)} intrinsic frames from {video_path.name}")
    return saved


@dataclass
class CalibrationOutcome:
    intrinsics: list[IntrinsicResult]
    extrinsics: list[ExtrinsicResult]
    calib_toml: Path


def calibrate_project(project, progress: Optional[ProgressFn] = None) -> CalibrationOutcome:
    """Run full calibration for a `Project`.

    Expects, per camera N (1-based):
      - intrinsic frames in `<intrinsic_frames>/camNN/`
      - the clicked extrinsic corners in `<extrinsic_points>/camNN/points.json`
        (produced by the GUI corner-picker; ordered row-major over the board)

    Writes intri.yml, extri.yml and Calib.toml into the calibration folder.
    """
    def log(msg: str) -> None:
        if progress:
            progress(msg)

    cfg = project.config
    cb = cfg.checkerboard
    n = cfg.num_cameras

    # ---- intrinsic ----
    intr: list[IntrinsicResult] = []
    for i in range(1, n + 1):
        frames_dir = project.intrinsic_cam_dir(i)
        log(f"[intrinsic] cam{i:02d}: calibrating from {frames_dir}")
        res = calibrate_intrinsic_camera(
            frames_dir, cb.corners_nb, cb.square_size, camera_index=i, progress=progress,
            board=cb,
        )
        log(f"[intrinsic] cam{i:02d}: RMS={res.rms_error:.3f}px "
            f"({res.frames_used}/{res.frames_total} frames)")
        for w in res.warnings:
            log(f"[intrinsic] cam{i:02d}: WARNING {w}")
        intr.append(res)

    # ---- extrinsic ----
    # Board squares are configured in mm; solve the extrinsics in METRES so the
    # world frame is metric (what Pose2Sim triangulation + OpenSim scaling
    # expect). solvePnP translations then come out in metres, not millimetres.
    #
    # The clicked corner PIXELS in points.json are never moved or reordered on
    # disk. But the 2D<->3D correspondence (which clicked corner is grid cell
    # (0,0), (1,0), ...) must be resolved so every camera shares one physical
    # origin/orientation — auto-detect returns different grid traversals when the
    # board is seen rotated. `align_extrinsics` figures this out (the EasyMocap
    # equivalent is storing keypoints3d per clicked point); it only affects the
    # internal correspondence, not the user's marks.
    intr_by_cam = {r.camera_index: r for r in intr}
    extr, _aligned, _ids = solve_project_extrinsics(project, intr_by_cam, progress=log)
    # note: does NOT write points.json back - the user's marks are untouched

    # ---- write yml + convert to Calib.toml ----
    write_intri_yml(project.intri_yml, intr)
    write_extri_yml(project.extri_yml, extr)
    log(f"[calib] wrote {project.intri_yml.name}, {project.extri_yml.name}")
    sizes = [r.image_size for r in intr]
    calib_toml = convert_yml_to_toml(project.intri_yml, project.extri_yml, sizes=sizes)
    log(f"[calib] wrote {calib_toml}")

    return CalibrationOutcome(intrinsics=intr, extrinsics=extr, calib_toml=calib_toml)


def solve_project_extrinsics(project, intr_by_cam: dict, progress: Optional[ProgressFn] = None):
    """Solve every camera's pose from its saved extrinsic corners (points.json).

    Plain checkerboard: `align_extrinsics` (corner-order search, origin = the marked
    corner 0). ChArUco: `charuco_extrinsics` (origin = corner id 0, fixed by the
    markers). Board squares are configured in mm; the extrinsics are solved in METRES
    so the world frame is metric (what Pose2Sim triangulation + OpenSim expect).

    Returns (results, corners_by_cam in solver order, ids_by_cam or None)."""
    def log(msg: str) -> None:
        if progress:
            progress(msg)

    n = project.config.num_cameras
    eb = project.config.extrinsic_cb()
    square_m = eb.square_size / 1000.0
    corners_by_cam, ids_by_cam = {}, {}
    for i in range(1, n + 1):
        if i not in intr_by_cam:
            continue
        points_file = project.extrinsic_points_file(i)
        if not points_file.exists():
            raise FileNotFoundError(
                f"cam{i:02d}: missing extrinsic corners {points_file}. "
                f"Detect (or click) the extrinsic board corners in the GUI first."
            )
        corners_by_cam[i] = load_clicked_points(points_file)
        ids_by_cam[i] = load_clicked_ids(points_file)
    if eb.is_charuco:
        log(f"[extrinsic] ChArUco board: origin = corner id 0 (same corner in every camera)")
        extr = charuco_extrinsics(intr_by_cam, corners_by_cam, ids_by_cam, eb, square_m,
                                  invert_z=getattr(eb, "invert_z", False), progress=log)
        return extr, corners_by_cam, ids_by_cam
    extr, aligned = align_extrinsics(
        intr_by_cam, corners_by_cam, eb.corners_nb, square_m,
        invert_z=getattr(eb, "invert_z", False), progress=log,
    )
    return extr, aligned, None


def resolve_extrinsics_only(project, progress: Optional[ProgressFn] = None) -> Path:
    """Re-solve ONLY the extrinsics from the saved corners, reusing the existing
    Calib.toml intrinsics, and patch the camera rotation/translation in place.

    Fast (no intrinsic re-calibration) — used by the 'Flip Z axis' toggle, which
    just changes the world convention (`checkerboard.invert_z`). Returns the
    Calib.toml path. Raises if there is no Calib.toml to reuse.
    """
    from types import SimpleNamespace
    from ..calib_check import read_calib_for_projection

    def log(msg: str) -> None:
        if progress:
            progress(msg)

    cb = project.config.checkerboard
    n = project.config.num_cameras
    calib_toml = next(iter(sorted(project.calibration_dir.glob("Calib*.toml"))), None)
    if calib_toml is None:
        raise FileNotFoundError("no Calib.toml yet — run a full calibration first")
    cams = read_calib_for_projection(calib_toml)
    if len(cams) < n:
        raise ValueError("Calib.toml has fewer cameras than the project — re-run "
                         "the full calibration")
    intr_by_cam = {i + 1: SimpleNamespace(K=cams[i]["K"], dist=cams[i]["dist"])
                   for i in range(n)}
    extr, _, _ = solve_project_extrinsics(project, intr_by_cam, progress=log)
    _patch_calib_extrinsics(calib_toml, {r.camera_index: r for r in extr})
    log(f"[calib] re-solved extrinsics (invert_z={getattr(cb, 'invert_z', False)})")
    return calib_toml


def _patch_calib_extrinsics(calib_toml: Path, results_by_cam: dict) -> None:
    """Overwrite each camera's `rotation`/`translation` line in Calib.toml with a
    freshly-solved ExtrinsicResult, leaving intrinsics/size untouched. Camera
    tables appear in index order (a `[metadata]` trailer is ignored)."""
    lines = Path(calib_toml).read_text().splitlines()
    cam_i = 0
    for k, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("[") and not s.startswith("[[") and s.lower() != "[metadata]":
            cam_i += 1
        elif s.startswith("rotation") and cam_i in results_by_cam:
            rv = np.asarray(results_by_cam[cam_i].rvec, float).ravel()
            lines[k] = f"rotation = [ {rv[0]}, {rv[1]}, {rv[2]},]"
        elif s.startswith("translation") and cam_i in results_by_cam:
            tv = np.asarray(results_by_cam[cam_i].T, float).ravel()
            lines[k] = f"translation = [ {tv[0]}, {tv[1]}, {tv[2]},]"
    Path(calib_toml).write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
# Automatic extrinsic corners (version 1: plain checkerboard + operator review)
# --------------------------------------------------------------------------- #
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV")


@dataclass
class AutoCornersResult:
    camera_index: int
    ok: bool
    points: Optional[np.ndarray] = None
    method: str = "none"
    frames_used: int = 0
    frames_tried: int = 0
    spread_px: float = 0.0
    origin_confident: bool = False
    origin_reason: str = ""
    square_colour: str = ""
    message: str = ""
    ids: Optional[np.ndarray] = None   # ChArUco corner ids (None for a plain grid)
    wrong_board: bool = False          # the pictures show another board than the settings


def board_setting_name(project, extrinsic: bool) -> str:
    """The 1. Project setting of the board of a step: "Extrinsic board" when the extrinsics
    use their own board, else "Calibration board"."""
    sep = bool(getattr(project.config, "separate_extrinsic_board", False))
    return "Extrinsic board" if extrinsic and sep else "Calibration board"


def auto_detect_extrinsic_corners(project, camera_index: int,
                                  save: bool = True) -> AutoCornersResult:
    """Detect the extrinsic board for one camera and place the origin.

    Uses every still frame in the camera's extrinsic folder plus up to 40 frames
    of a calibration video stored there, median-fused. The corners are saved to
    points.json marked `reviewed: false`; the operator still has to confirm the
    origin and accept (or fine-tune) them in the GUI.
    """
    import cv2
    from .board_detect import detect_in_frames, iter_video_frames
    from .origin import canonicalize

    cb = project.config.extrinsic_cb()
    folder = project.extrinsic_cam_dir(camera_index)
    imgs = sorted(p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    vids = sorted(p for p in folder.glob("*") if p.suffix in VIDEO_EXTS)

    first_img = None

    def frames():
        nonlocal first_img
        for p in imgs:
            im = cv2.imread(str(p))
            if im is not None:
                if first_img is None:
                    first_img = im
                yield im
        for v in vids:
            for im in iter_video_frames(v, 40):
                if first_img is None:
                    first_img = im
                yield im

    eb = project.config.extrinsic_cb()
    # A board other than the settings' (e.g. a ChArUco board with the board type still on
    # Checkerboard) gives wrong corners, not "not found": check the first frames first.
    from .charuco import board_mismatch
    first = frames()
    try:
        wrong = board_mismatch(first, eb, where=board_setting_name(project, True))
    finally:
        first.close()
    if wrong:
        return AutoCornersResult(camera_index, False, method="wrong_board", message=wrong,
                                 wrong_board=True)
    if eb.is_charuco:
        return _auto_detect_charuco(project, camera_index, eb, frames(), save)

    det = detect_in_frames(frames(), cb.corners_nb, max_frames=len(imgs) + 40 * len(vids))
    res = AutoCornersResult(camera_index, det.ok, method=det.method,
                            frames_used=det.frames_used, frames_tried=det.frames_tried,
                            spread_px=det.spread_px)
    if not det.ok or first_img is None:
        res.message = ("board not found automatically - use the 4-corner mode"
                       if det.frames_tried else "no extrinsic frame or video found")
        return res
    guess = canonicalize(first_img, det.points, cb.corners_nb,
                         origin_square=getattr(cb, "origin_square", ""),
                         invert_z=getattr(cb, "invert_z", False))
    res.points = guess.points
    res.origin_confident = bool(guess.confident)
    res.origin_reason = guess.reason
    res.square_colour = guess.square_colour
    res.message = (f"found in {det.frames_used}/{det.frames_tried} frames ({det.method}); "
                   f"origin: {guess.reason}" + ("" if guess.confident else " - please confirm"))
    if save:
        save_clicked_points(project.extrinsic_points_file(camera_index), guess.points, meta={
            "source": "auto", "method": str(det.method), "frames_used": int(det.frames_used),
            "spread_px": round(float(det.spread_px), 3), "origin_confident": bool(guess.confident),
            "origin_confirmed": False, "reviewed": False,
        })
    return res


def _auto_detect_charuco(project, camera_index: int, eb, frames, save: bool,
                         max_frames: int = 60) -> AutoCornersResult:
    """ChArUco corners of the static extrinsic board, aligned to the printed board in every
    frame (`charuco.align_detection`) and median-fused over the frames. The origin is corner
    id 0 by construction, so it is marked confirmed."""
    from .charuco import align_detection, detect_charuco, fuse_static, n_corners

    dets, tried = [], 0
    for im in frames:
        if tried >= max_frames:
            break
        tried += 1
        d = detect_charuco(im, eb)
        if d.ok:
            dets.append(align_detection(im, d, eb))
    pts, ids, spread = fuse_static(dets)
    res = AutoCornersResult(camera_index, pts is not None, method="charuco",
                            frames_used=len(dets), frames_tried=tried, spread_px=spread)
    total = n_corners(eb)
    if pts is None:
        res.message = ("ChArUco board not found (move it closer / check the board settings)"
                       if tried else "no extrinsic frame or video found")
        return res
    res.points = pts
    res.origin_confident = True
    res.origin_reason = "ChArUco corner id 0"
    has0 = bool((ids == 0).any())
    aligned = sum(d.method.endswith("+aligned") for d in dets)
    res.message = (f"{len(ids)}/{total} ChArUco corners, found in {len(dets)}/{tried} frames "
                   f"(aligned to the board pattern in {aligned}); "
                   f"origin = corner id 0" + ("" if has0 else " (outside this view - fine)"))
    if save:
        save_clicked_points(project.extrinsic_points_file(camera_index), pts, ids=ids, meta={
            "source": "auto", "method": "charuco", "frames_used": int(len(dets)),
            "frames_aligned": int(aligned),
            "spread_px": round(float(spread), 3), "origin_confident": True,
            "origin_confirmed": True, "reviewed": True,
        })
    res.ids = ids
    return res


def assess_project_calibration(project, outcome=None):
    """Red/yellow/green report for the current calibration (see quality.py).

    Re-solves the extrinsics from the saved corners with the intrinsics in
    Calib.toml (or `outcome`'s fresh intrinsics) so it always matches the files
    on disk.
    """
    from types import SimpleNamespace
    from ..calib_check import read_calib_for_projection
    from .quality import assess

    cb = project.config.checkerboard
    n = project.config.num_cameras
    if outcome is not None:
        intr_by_cam = {r.camera_index: r for r in outcome.intrinsics}
    else:
        calib = next(iter(sorted(project.calibration_dir.glob("Calib*.toml"))), None)
        if calib is None:
            raise FileNotFoundError("no Calib.toml yet - run the calibration first")
        cams = read_calib_for_projection(calib)
        intr_by_cam = {i + 1: SimpleNamespace(K=cams[i]["K"], dist=cams[i]["dist"])
                       for i in range(min(n, len(cams)))}
    eb = project.config.extrinsic_cb()
    square_m = eb.square_size / 1000.0
    extr, aligned, ids = solve_project_extrinsics(project, intr_by_cam)
    if ids is not None:
        from .quality import assess_charuco
        return assess_charuco(intr_by_cam, aligned, ids, extr, eb, square_m,
                              invert_z=getattr(eb, "invert_z", False))
    return assess(intr_by_cam, aligned, extr, eb.corners_nb, square_m,
                  invert_z=getattr(eb, "invert_z", False))
