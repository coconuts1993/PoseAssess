"""4-corner mode on ChArUco boards: the grid from 4 clicks is aligned to the printed board
(ECC over the whole pattern), then numbered from the pattern. Synthetic floor-board views
with noisy clicks in random order; the cases include small and oblique views where snapping
single corners (board_detect.corners_from_outer4) lands on the marker edges."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from poseassess.core.calibration import charuco as ch

from synth import look_at, make_K
from test_charuco_calibration import charuco_cb, render


def _view(cols, rows, square_m, size, hfov, dist, height, az_deg, dist_coeffs=None, seed=0):
    cb = charuco_cb(cols, rows, square_m * 1000.0)
    K = make_K(size[0], size[1], hfov)
    a = np.deg2rad(az_deg)
    rvec, tvec = look_at((dist * np.cos(a), dist * np.sin(a), height), (0.0, 0.0, 0.0))
    img = render(cb, square_m, rvec, tvec, K, size=size, blur=0.8, seed=seed)
    ids = np.arange(ch.n_corners(cb))
    if dist_coeffs is not None:
        img = _distort(img, K, dist_coeffs)
    true, _ = cv2.projectPoints(ch.world_points(cb, ids, square_m), rvec, tvec, K, dist_coeffs)
    return cb, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), true.reshape(-1, 2)


def _distort(img, K, dist_coeffs):
    h, w = img.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    und = cv2.undistortPoints(np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2), K,
                              dist_coeffs, P=K).reshape(h, w, 2)
    return cv2.remap(img, und[..., 0], und[..., 1], cv2.INTER_LINEAR, borderValue=(110, 110, 110))


def _clicks(cb, true, seed):
    rows, per_row = cb.corners_nb
    g = true.reshape(rows, per_row, 2)
    outer = np.array([g[0, 0], g[0, -1], g[-1, -1], g[-1, 0]])
    rng = np.random.default_rng(seed)
    return (outer + rng.normal(0, 1.5, outer.shape))[rng.permutation(4)]


CASES = [
    # cols, rows, square, size, hfov, distance, height, azimuth
    (4, 3, 0.055, (640, 480), 58, 1.2, 0.9, 0),
    (4, 3, 0.055, (640, 480), 58, 1.2, 0.9, 180),
    (4, 3, 0.055, (640, 480), 58, 1.2, 0.9, 270),
    (4, 3, 0.055, (640, 480), 58, 2.0, 1.1, 0),
    (4, 3, 0.055, (1280, 720), 70, 2.0, 1.1, 180),
    (4, 3, 0.090, (640, 480), 58, 2.5, 1.2, 0),
    (7, 5, 0.036, (1280, 720), 70, 1.2, 0.9, 180),
    (7, 5, 0.036, (640, 480), 58, 1.2, 0.9, 0),
]


@pytest.mark.parametrize("case", CASES, ids=[f"{c[0]}x{c[1]}-{c[3][0]}-d{c[5]}-az{c[7]}"
                                              for c in CASES])
def test_grid_from_clicks_lands_on_the_corners(case):
    cols, rows, sq, size, hfov, dist, height, az = case
    cb, gray, true = _view(cols, rows, sq, size, hfov, dist, height, az, seed=az)
    pts, score = ch.grid_from_clicks(gray, cb, _clicks(cb, true, seed=az + 1))
    assert score >= ch.MATCH_MIN
    known = ch.detect_charuco(gray, cb)
    pts, ids, _, margin = ch.ids_from_grid(gray, pts, cb, known=known)
    err = np.linalg.norm(pts - true[ids], axis=1)
    assert err.max() < 1.0, (err.round(2), score)
    if (cols + rows) % 2 == 1:
        # the squares change colour under a half turn: the numbering is never in doubt
        assert margin > 0.05


def test_grid_from_clicks_with_lens_distortion():
    """A wide webcam's barrel distortion is not in the homography; over one board it stays
    well under a pixel."""
    cb, gray, true = _view(4, 3, 0.055, (640, 480), 70, 1.3, 0.9, 30,
                           dist_coeffs=np.array([-0.28, 0.09, 0, 0, 0], float))
    pts, score = ch.grid_from_clicks(gray, cb, _clicks(cb, true, seed=5))
    pts, ids, _, _ = ch.ids_from_grid(gray, pts, cb)
    assert np.linalg.norm(pts - true[ids], axis=1).max() < 1.0


def test_unreadable_board_scores_below_match_min():
    """A board a few pixels per square cannot be trusted: the GUI warns below MATCH_MIN."""
    cb, gray, true = _view(7, 5, 0.036, (640, 480), 58, 3.0, 1.3, 90)
    _, score = ch.grid_from_clicks(gray, cb, _clicks(cb, true, seed=2))
    assert score < ch.MATCH_MIN
