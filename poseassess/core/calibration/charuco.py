"""ChArUco boards: detection and 3D corner coordinates.

A ChArUco board is a checkerboard with an ArUco marker in every white square. Every inner
corner has a fixed id, so

* a partly visible / partly occluded board still gives usable corners (each with its id),
* the origin (corner id 0) and the axes are the SAME physical corner and directions in
  every camera - no origin has to be chosen or confirmed by hand.

Board convention (`CheckerboardConfig` with ``board_type = "charuco"``): the board has
``squares = (corners_nb[1] + 1, corners_nb[0] + 1)`` columns x rows of squares, as printed
(OpenCV ``CharucoBoard((cols, rows), ...)``), ``square_size`` / ``marker_mm`` in mm,
``aruco_dict`` and ``id_offset`` (id of the first marker). Corner id k sits at column
``k % (cols - 1)`` and row ``k // (cols - 1)`` of the inner-corner grid, i.e. ids are
row-major over ``corners_nb = [rows - 1, cols - 1]`` - the same order as the plain
checkerboard object points, so a fully visible board gives exactly the checkerboard
correspondences.

Detection (`detect_charuco`): the default OpenCV detector, then a sub-pixel / refine-markers
detector, then aggressive thresholds that also interpolate corners next to a single marker
(far / small boards), each on the image and on a 2x up-sampled copy; the first result with
every corner wins, otherwise the one with the most corners. The aggressive parameters are
only a fallback: used alone they produce spurious markers that make the whole board fail
at close range.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# A detection counts with at least MIN_CORNERS corners (enough for a pose); an intrinsic
# view needs MIN_INTRINSIC corners that are not all on one line.
MIN_CORNERS = 4
MIN_INTRINSIC = 6


@dataclass
class CharucoDetection:
    points: Optional[np.ndarray]    # (N, 2) pixels
    ids: Optional[np.ndarray]       # (N,) int corner ids
    n_total: int = 0                # corners on the board
    method: str = "none"

    @property
    def ok(self) -> bool:
        return self.ids is not None and len(self.ids) >= MIN_CORNERS


def _dictionary(name: str):
    import cv2
    name = "DICT_" + str(name).upper().replace("DICT_", "")
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"unknown ArUco dictionary {name!r}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


_BOARDS: dict = {}


def make_board(cb):
    """OpenCV CharucoBoard for a `CheckerboardConfig` (units: mm)."""
    import cv2
    cols, rows = cb.squares
    key = (cols, rows, float(cb.square_size), float(cb.marker_mm), str(cb.aruco_dict),
           int(cb.id_offset))
    if key in _BOARDS:
        return _BOARDS[key]
    dic = _dictionary(cb.aruco_dict)
    n_markers = (cols * rows) // 2
    if int(cb.id_offset) + n_markers > dic.bytesList.shape[0]:
        raise ValueError(f"{cb.aruco_dict} has only {dic.bytesList.shape[0]} markers; a "
                         f"{cols}x{rows} board from id {cb.id_offset} needs {n_markers}")
    ids = np.arange(int(cb.id_offset), int(cb.id_offset) + n_markers, dtype=np.int32)
    board = cv2.aruco.CharucoBoard((cols, rows), float(cb.square_size), float(cb.marker_mm),
                                   dic, ids)
    _BOARDS[key] = board
    return board


_DETECTORS: dict = {}


def _detectors(cb):
    import cv2
    board = make_board(cb)
    key = id(board)
    if key in _DETECTORS:
        return _DETECTORS[key]
    cp = cv2.aruco.CharucoParameters()
    cp.tryRefineMarkers = True
    dp1 = cv2.aruco.DetectorParameters()
    dp1.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dp1.minMarkerPerimeterRate = 0.01
    dp2 = cv2.aruco.DetectorParameters()
    dp2.adaptiveThreshWinSizeMin, dp2.adaptiveThreshWinSizeMax = 3, 53
    dp2.adaptiveThreshWinSizeStep = 4
    dp2.minMarkerPerimeterRate = 0.01
    dp2.perspectiveRemovePixelPerCell = 8
    dp2.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    cp2 = cv2.aruco.CharucoParameters()
    cp2.tryRefineMarkers = True
    cp2.minMarkers = 1
    dets = [("default", cv2.aruco.CharucoDetector(board)),
            ("refine", cv2.aruco.CharucoDetector(board, cp, dp1)),
            ("far", cv2.aruco.CharucoDetector(board, cp2, dp2))]
    _DETECTORS[key] = dets
    return dets


def n_corners(cb) -> int:
    cols, rows = cb.squares
    return (cols - 1) * (rows - 1)


def detect_charuco(img: np.ndarray, cb, upscale: bool = True) -> CharucoDetection:
    """ChArUco corners in one image (BGR or gray): ids sorted ascending."""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    total = n_corners(cb)
    best = CharucoDetection(None, None, total)
    big = None
    for scale in ((1, 2) if upscale else (1,)):
        if scale == 2:
            if max(gray.shape) > 2400:
                break
            big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        for name, det in _detectors(cb):
            cc, ci, _mc, _mi = det.detectBoard(gray if scale == 1 else big)
            if ci is None or len(ci) == 0:
                continue
            n = len(ci)
            if best.ids is None or n > len(best.ids):
                pts = cc.reshape(-1, 2).astype(np.float64)
                if scale == 2:
                    pts = (pts + 0.5) / 2.0 - 0.5  # pixel centres under resize
                ids = ci.reshape(-1).astype(int)
                o = np.argsort(ids)
                best = CharucoDetection(pts[o], ids[o], total,
                                        name if scale == 1 else f"{name}@x2")
            if best.ids is not None and len(best.ids) >= total:
                return _refine(gray, best, cb)
    return _refine(gray, best, cb)


def _refine(gray: np.ndarray, det: CharucoDetection, cb) -> CharucoDetection:
    """cornerSubPix on the ChArUco corners. Needed: OpenCV's interpolated ChArUco corners
    are offset by about +0.5 px (measured on OpenCV 4.11 with an axis-aligned synthetic
    board: exactly +0.49 px in x and y); the saddle-point refinement removes it. The window
    is sized to the corner spacing so it never jumps to a neighbouring corner."""
    import cv2
    if det.points is None or len(det.points) == 0:
        return det
    p = det.points
    if len(p) >= 2:
        d = np.linalg.norm(p[:, None] - p[None], axis=2)
        d[d == 0] = np.inf
        spacing = float(np.median(d.min(axis=1)))
    else:
        spacing = 20.0
    per_row = cb.squares[0] - 1
    # the window must stay inside the white rim around the markers, or the marker edges
    # pull the corner (half the rim width, as a fraction of the square)
    rim = 0.5 * (1.0 - cb.marker_mm / float(cb.square_size))
    win = int(max(2, min(11, round(spacing * rim * 0.9))))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    ref = cv2.cornerSubPix(gray, p.reshape(-1, 1, 2).astype(np.float32), (win, win), (-1, -1),
                           crit).reshape(-1, 2).astype(np.float64)
    # a corner whose refinement runs away is not a clean saddle (occluder edge, glare,
    # motion blur): drop it rather than keep a biased position
    keep = np.linalg.norm(ref - p, axis=1) <= max(1.0, 0.15 * spacing)
    ids = det.ids[keep]
    ref = ref[keep]
    if per_row < 3 or det.n_total // per_row < 3:
        # a grid of fewer than 3x3 corners has too few neighbours to cross-check
        return CharucoDetection(ref, ids, det.n_total, det.method)
    good = _locally_consistent(ref, ids, per_row, spacing)
    return CharucoDetection(ref[good], ids[good], det.n_total, det.method)


def _locally_consistent(pts: np.ndarray, ids: np.ndarray, per_row: int, spacing: float,
                        tol_frac: float = 0.06) -> np.ndarray:
    """Mask of corners that agree with an affine fit of their grid neighbours (lens
    distortion is negligible over one square, a wrong corner - e.g. next to a hand or the
    board edge - is not). Iteratively drops the worst offender; corners with fewer than
    3 detected neighbours cannot be checked and are dropped."""
    n = len(ids)
    if n == 0:
        return np.zeros(0, bool)
    g = np.stack([ids % per_row, ids // per_row], 1).astype(float)
    tol = max(1.0, tol_frac * spacing)
    alive = np.ones(n, bool)
    for _ in range(n):
        res = np.full(n, -1.0)
        for i in np.nonzero(alive)[0]:
            nb = alive & (np.abs(g - g[i]).max(axis=1) <= 1.0)
            nb[i] = False
            if nb.sum() < 3:
                res[i] = np.inf
                continue
            A = np.column_stack([g[nb], np.ones(nb.sum())])
            coef, *_ = np.linalg.lstsq(A, pts[nb], rcond=None)
            res[i] = float(np.linalg.norm(np.array([*g[i], 1.0]) @ coef - pts[i]))
        worst = int(np.argmax(res))
        if res[worst] <= tol:
            break
        alive[worst] = False
        if alive.sum() < 4:
            break
    return alive



def board_points(cb, ids: Sequence[int], unit_scale: float = 1.0) -> np.ndarray:
    """(N, 3) corner coordinates in the board plane, z = 0, same layout as
    `intrinsic._object_points` (x along the columns, y along the rows), times
    `unit_scale` (mm -> other units)."""
    ids = np.asarray(ids, int).reshape(-1)
    cols, _rows = cb.squares
    per_row = cols - 1
    out = np.zeros((len(ids), 3), np.float64)
    out[:, 0] = (ids % per_row) * float(cb.square_size) * unit_scale
    out[:, 1] = (ids // per_row) * float(cb.square_size) * unit_scale
    return out


def world_points(cb, ids: Sequence[int], square: float, invert_z: bool = False) -> np.ndarray:
    """(N, 3) world coordinates of corners `ids`, with the extrinsic convention of
    `extrinsic._object_points_x5`: origin at corner 0, X along the corners_nb[0] direction
    (down the rows), Y along corners_nb[1] (along a row), Z = X x Y out of the printed face,
    `square` = square size in world units. `invert_z` negates X (flips Z)."""
    ids = np.asarray(ids, int).reshape(-1)
    cols, _rows = cb.squares
    per_row = cols - 1
    sx = -1.0 if invert_z else 1.0
    out = np.zeros((len(ids), 3), np.float64)
    out[:, 0] = sx * (ids // per_row) * square
    out[:, 1] = (ids % per_row) * square
    return out


def spread_ok(points: np.ndarray, min_ratio: float = 0.15) -> bool:
    """True when the corners are not (almost) on one line - calibrateCamera's initial
    homography needs a 2D spread."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) < MIN_INTRINSIC:
        return False
    sv = np.linalg.svd(p - p.mean(0), compute_uv=False)
    return bool(sv[0] > 0 and sv[1] > min_ratio * sv[0])


def fuse_static(dets: Sequence[CharucoDetection], min_frac: float = 0.3,
                outlier_px: float = 2.0) -> tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """Median-fuse detections of a STATIC board seen by a fixed camera: per corner id the
    median position over the frames that saw it; ids seen in fewer than `min_frac` of the
    frames are dropped. Returns (points, ids, median spread px)."""
    dets = [d for d in dets if d.ok]
    if not dets:
        return None, None, 0.0
    by_id: dict[int, list] = {}
    for d in dets:
        for i, p in zip(d.ids, d.points):
            by_id.setdefault(int(i), []).append(p)
    need = max(1, int(np.ceil(min_frac * len(dets))))
    ids, pts, spreads = [], [], []
    for i in sorted(by_id):
        arr = np.asarray(by_id[i], np.float64)
        if len(arr) < need:
            continue
        med = np.median(arr, axis=0)
        dist = np.linalg.norm(arr - med, axis=1)
        keep = dist <= max(outlier_px, 3.0 * float(np.median(dist)) + 1e-9)
        med = np.median(arr[keep], axis=0)
        ids.append(i)
        pts.append(med)
        spreads.append(float(np.median(np.linalg.norm(arr[keep] - med, axis=1))))
    if not ids:
        return None, None, 0.0
    return np.asarray(pts), np.asarray(ids, int), float(np.median(spreads))


def draw_board_pdf_hint(cb) -> str:
    cols, rows = cb.squares
    return (f"ChArUco {cols}x{rows} squares, square {cb.square_size:g} mm, marker "
            f"{cb.marker_mm:g} mm, {cb.aruco_dict}" + (f", first id {cb.id_offset}"
                                                       if cb.id_offset else ""))
