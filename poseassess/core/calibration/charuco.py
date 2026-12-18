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
# 4-corner mode: below this correlation with the printed board the view is too small or
# blurred for the filled-in corners to be trusted (measured on synthetic views: every grid
# within 1 px scored >= 0.42, every grid off by more scored <= 0.27)
MATCH_MIN = 0.35
# align_detection: minimum ECC correlation of the aligned board with the image
ALIGN_MIN_RHO = 0.7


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


def ids_from_grid(img: np.ndarray, grid_pts: np.ndarray, cb, px_per_square: int = 24,
                  known: "CharucoDetection | None" = None):
    """Number a full grid of ChArUco corners found WITHOUT ids (e.g. 4-corner mode, when
    the markers are too small or blurred to decode).

    `grid_pts` = (rows*per_row, 2) inner corners, row-major, in any of the 4 orientations
    that keep the grid shape (identity, 180 deg, two mirrors). Each orientation is tested
    by warping the image onto the printed board and correlating it with the rendered
    board (markers included): the right one matches, the others put different marker
    patterns on top of each other.

    `known`: corners the detector did decode (>= 2) in the same image; when given, the
    orientation that puts them on their own ids wins (the correlation is still reported).

    Returns (points, ids, score, margin): points re-ordered so that points[k] is corner id
    k, normalised correlation of the best orientation and its lead over the runner-up.
    """
    import cv2
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cols, rows = cb.squares
    per_row, nrow = cols - 1, rows - 1
    pts = np.asarray(grid_pts, np.float64).reshape(nrow, per_row, 2)
    s = int(px_per_square)
    board = make_board(cb)
    ref = board.generateImage((cols * s, rows * s), marginSize=0, borderBits=1)
    ref = ref.astype(np.float32)
    gx, gy = np.meshgrid(np.arange(1, cols), np.arange(1, rows))
    board_px = np.stack([gx.ravel() * s - 0.5, gy.ravel() * s - 0.5], 1)   # id order
    # compare the inner part of the board (the outer half squares may be cut by fingers)
    m = s // 2
    cands = (pts, pts[::-1, ::-1], pts[:, ::-1], pts[::-1, :])
    scores = []
    for cand in cands:
        H, _ = cv2.findHomography(board_px, cand.reshape(-1, 2))
        if H is None:
            scores.append(-1.0)
            continue
        warped = cv2.warpPerspective(gray, H, (cols * s, rows * s),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        a = warped[m:-m, m:-m].ravel()
        b = ref[m:-m, m:-m].ravel()
        a = a - a.mean()
        b = b - b.mean()
        scores.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
    order = np.argsort(scores)[::-1]
    best = int(order[0])
    margin = scores[best] - scores[int(order[1])]
    if known is not None and known.ids is not None and len(known.ids) >= 2:
        kid = np.asarray(known.ids, int).reshape(-1)
        kpt = np.asarray(known.points, np.float64).reshape(-1, 2)
        ok = kid < nrow * per_row
        dist = [float(np.median(np.linalg.norm(c.reshape(-1, 2)[kid[ok]] - kpt[ok], axis=1)))
                for c in cands]
        spacing = float(np.median(np.linalg.norm(np.diff(pts, axis=1), axis=2)))
        j = int(np.argmin(dist))
        if dist[j] < 0.25 * spacing:
            if j != best:
                margin = 0.0
            best = j
    ids = np.arange(nrow * per_row, dtype=np.int32)
    return cands[best].reshape(-1, 2).copy(), ids, scores[best], margin


def _board_ncc(gray: np.ndarray, H: np.ndarray, ref: np.ndarray, border: int) -> float:
    """Normalised correlation of the image, warped onto the board by H (board -> image),
    with the rendered board `ref`; the outer `border` pixels and pixels outside the image
    are left out."""
    import cv2
    size = (ref.shape[1], ref.shape[0])
    warped = cv2.warpPerspective(gray, H, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    inside = cv2.warpPerspective(np.full(gray.shape[:2], 255, np.uint8), H, size,
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    if border > 0:
        inside[:border] = inside[-border:] = False
        inside[:, :border] = inside[:, -border:] = False
    a = warped[inside].astype(np.float64)
    b = ref[inside].astype(np.float64)
    if a.size < 50:
        return -1.0
    a -= a.mean()
    b -= b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def grid_from_clicks(img: np.ndarray, cb, clicks, max_px_per_square: int = 40):
    """Full inner-corner grid of a ChArUco board from 4 clicks on its outermost inner corners
    (4-corner mode), for boards whose markers the detector cannot read.

    The 4 clicks (any order) give a homography printed board -> image up to the 4 rotations
    of the board (a printed face is never seen mirrored). For each rotation the board,
    rendered at about the image's pixels per square, is aligned to the image with ECC
    (`cv2.findTransformECC`, homography), which uses the whole pattern instead of snapping
    single corners: the markers sit only 1/8 square from every corner and pull a saddle-point
    refinement off the corner in small or oblique views (`board_detect.corners_from_outer4`
    was off by more than 1 px on 62 % of 144 synthetic views, this on 15 %: small or very
    oblique boards, all scoring below `MATCH_MIN`). An alignment that drifts away from the
    clicks falls back to the clicks. The rotation that correlates best with the image wins.

    Returns (points, score): the (rows-1) x (cols-1) corners, row-major in the winning
    rotation - number them with `ids_from_grid` - and that rotation's correlation with the
    board (below `MATCH_MIN` the corners are not reliable).
    """
    import cv2
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cols, rows = cb.squares
    per_row, nrow = cols - 1, rows - 1
    q = np.asarray(clicks, np.float64).reshape(4, 2)
    ctr = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - ctr[1], q[:, 0] - ctr[0]))]   # clockwise on screen
    spacing = np.linalg.norm(q - np.roll(q, 1, 0), axis=1).sum() / (2 * (per_row + nrow - 2))
    s = int(np.clip(round(spacing), 10, max_px_per_square))
    ref = make_board(cb).generateImage((cols * s, rows * s), marginSize=0,
                                       borderBits=1).astype(np.float32)
    gx, gy = np.meshgrid(np.arange(1, cols), np.arange(1, rows))
    board_px = np.stack([gx.ravel() * s - 0.5, gy.ravel() * s - 0.5], 1)   # id order
    outer = board_px[[0, per_row - 1, nrow * per_row - 1, (nrow - 1) * per_row]]  # clockwise
    g32 = gray.astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    best = (-2.0, None)
    for k in range(4):
        dst = np.roll(q, -k, axis=0)
        H0 = cv2.getPerspectiveTransform(outer.astype(np.float32), dst.astype(np.float32))
        H = H0.astype(np.float64)
        try:
            _, He = cv2.findTransformECC(ref, g32, H0.astype(np.float32), cv2.MOTION_HOMOGRAPHY,
                                         crit, None, 3)
            He = He.astype(np.float64)
            moved = cv2.perspectiveTransform(outer.reshape(-1, 1, 2), He).reshape(-1, 2) - dst
            if np.linalg.norm(moved, axis=1).max() <= max(4.0, 0.4 * spacing):
                H = He
        except cv2.error:
            pass                         # no convergence (wrong rotation, blur): keep the clicks
        score = _board_ncc(gray, H, ref, s // 2)
        if score > best[0]:
            best = (score, H)
    score, H = best
    pts = cv2.perspectiveTransform(board_px.reshape(-1, 1, 2), H).reshape(-1, 2)
    return pts, float(score)


def align_detection(img: np.ndarray, det: CharucoDetection, cb,
                    max_px_per_square: int = 40) -> CharucoDetection:
    """Re-place the detected corners of a STATIC board view (extrinsics) by aligning the
    whole printed board to the image.

    The detector places each corner by itself, and in small or oblique views the markers
    (1/8 square from every corner) pull some corners 1.5-3.5 px off: on 55 synthetic floor
    views 23 had a corner more than 1 px off. A homography from the detected corners,
    refined with ECC over the rendered board (squares and markers), puts every corner within
    0.6 px on the same views, also with a wide lens's barrel distortion (k1 = -0.28; a board
    covers too little of the image for the distortion to leave the homography). Returns the
    detection unchanged when it has fewer than 4 corners, they lie on one line, ECC does not
    converge, matches the pattern badly (ECC correlation below `ALIGN_MIN_RHO`) or disagrees
    with the detection (median > max(1.5 px, 1/4 square)). Not for intrinsics: there the
    corners must keep the lens distortion.
    """
    import cv2
    if det.ids is None or len(det.ids) < 4:
        return det
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cols, rows = cb.squares
    per_row = cols - 1
    ids = np.asarray(det.ids, int)
    pts = np.asarray(det.points, np.float64)
    gx, gy = ids % per_row + 1, ids // per_row + 1
    steps = [np.linalg.norm(pts[a] - pts[b]) for a in range(len(ids)) for b in range(a + 1, len(ids))
             if abs(gx[a] - gx[b]) + abs(gy[a] - gy[b]) == 1]
    if not steps:
        return det
    spacing = float(np.median(steps))
    s = int(np.clip(round(spacing), 10, max_px_per_square))
    board_px = np.stack([gx * s - 0.5, gy * s - 0.5], 1).astype(np.float64)
    if np.linalg.matrix_rank(np.column_stack([board_px, np.ones(len(ids))])) < 3:
        return det                                    # corners on one line: no homography
    H0, _ = cv2.findHomography(board_px, pts, cv2.RANSAC, max(1.0, 0.1 * spacing))
    if H0 is None:
        return det
    ref = make_board(cb).generateImage((cols * s, rows * s), marginSize=0,
                                       borderBits=1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    try:
        rho, H = cv2.findTransformECC(ref, gray.astype(np.float32), H0.astype(np.float32),
                                      cv2.MOTION_HOMOGRAPHY, crit, None, 3)
    except cv2.error:
        return det
    aligned = cv2.perspectiveTransform(board_px.reshape(-1, 1, 2),
                                       H.astype(np.float64)).reshape(-1, 2)
    # A wrong alignment matches the pattern badly: on synthetic views every alignment that
    # helped had an ECC correlation >= 0.8, the two that made a view worse 0.26 and 0.46.
    # The detection itself may be 2-3 px off on most corners of a small board, so it only
    # has to agree loosely.
    if (rho < ALIGN_MIN_RHO
            or np.median(np.linalg.norm(aligned - pts, axis=1)) > max(1.5, 0.25 * spacing)):
        return det
    return CharucoDetection(aligned, det.ids, det.n_total, det.method + "+aligned")
