"""Extrinsic ChArUco corners aligned to the printed board (charuco.align_detection): in small
or oblique floor views the detector places single corners 1.5-3.5 px off; the board aligned
with ECC over the whole pattern puts them back (synthetic views with known ground truth)."""
from __future__ import annotations

import numpy as np
import pytest

from poseassess.core.calibration import charuco as ch

from test_charuco_four_click import _view

CASES = [
    # cols, rows, square, size, hfov, distance, height, azimuth: detector off by 1.6-3.6 px
    (4, 3, 0.055, (640, 480), 58, 1.2, 0.9, 135),
    (4, 3, 0.055, (640, 480), 58, 1.2, 0.9, 315),
    (4, 3, 0.055, (1280, 720), 70, 2.0, 1.1, 135),
    (4, 3, 0.090, (640, 480), 58, 2.0, 1.1, 45),
    (4, 3, 0.090, (1280, 720), 70, 2.0, 1.1, 135),
    (7, 5, 0.036, (1280, 720), 70, 1.2, 0.9, 180),
]


@pytest.mark.parametrize("case", CASES, ids=[f"{c[0]}x{c[1]}-{c[3][0]}-d{c[5]}-az{c[7]}"
                                              for c in CASES])
def test_aligned_corners_beat_single_corner_detection(case):
    cols, rows, sq, size, hfov, dist, height, az = case
    cb, gray, true = _view(cols, rows, sq, size, hfov, dist, height, az, seed=az)
    det = ch.detect_charuco(gray, cb)
    assert det.ok
    before = np.linalg.norm(det.points - true[det.ids], axis=1).max()
    al = ch.align_detection(gray, det, cb)
    after = np.linalg.norm(al.points - true[al.ids], axis=1).max()
    assert al.method.endswith("+aligned")
    assert np.array_equal(al.ids, det.ids)
    assert after < 0.75, (before, after)
    assert after < before


def test_aligned_corners_with_lens_distortion():
    cb, gray, true = _view(4, 3, 0.055, (640, 480), 62, 1.3, 0.9, 135,
                           dist_coeffs=np.array([-0.28, 0.09, 0, 0, 0], float), seed=1)
    det = ch.detect_charuco(gray, cb)
    assert det.ok
    al = ch.align_detection(gray, det, cb)
    assert np.linalg.norm(al.points - true[al.ids], axis=1).max() < 0.75


def test_too_few_or_collinear_corners_are_left_alone():
    cb, gray, true = _view(7, 5, 0.036, (1280, 720), 70, 1.2, 0.9, 0, seed=0)
    det = ch.detect_charuco(gray, cb)
    assert det.ok and len(det.ids) >= 6
    three = ch.CharucoDetection(det.points[:3], det.ids[:3], det.n_total, det.method)
    assert ch.align_detection(gray, three, cb) is three
    row = det.ids < cb.squares[0] - 1                 # the first row of corners: one line
    line = ch.CharucoDetection(det.points[row], det.ids[row], det.n_total, det.method)
    if len(line.ids) >= 4:
        assert ch.align_detection(gray, line, cb) is line
