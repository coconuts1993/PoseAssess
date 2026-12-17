"""ChArUco calibration board: detection, intrinsics from partial views, extrinsics with the
origin fixed by the marker ids (synthetic views with known ground truth)."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from poseassess.core.calibration import charuco as ch
from poseassess.core.project import CheckerboardConfig, Project, ProjectConfig

from synth import look_at, make_K

PPM = 8.0  # board image pixels per mm


def charuco_cb(cols=7, rows=5, square=35.0, **kw):
    return CheckerboardConfig(corners_nb=[rows - 1, cols - 1], square_size=square,
                              board_type="charuco", **kw)


def board_image(cb):
    cols, rows = cb.squares
    w, h = int(cols * cb.square_size * PPM), int(rows * cb.square_size * PPM)
    return ch.make_board(cb).generateImage((w, h), marginSize=0, borderBits=1)


def board_to_world(cb, square_m):
    """Homography board-image pixel -> world (X, Y) metres on the Z = 0 plane, with the
    calibration convention (origin corner id 0, X down the rows, Y along a row)."""
    s = square_m / cb.square_size  # metres per mm
    sq = square_m
    c = 0.5 * s / PPM  # board-image pixel u covers mm [u, u+1] / PPM: centre at u + 0.5
    return np.array([[0, s / PPM, c - sq], [s / PPM, 0, c - sq], [0, 0, 1]], np.float64)


def render(cb, square_m, rvec, tvec, K, size=(1280, 720), occlude=None, blur=0.6, seed=0):
    img = board_image(cb)
    R, _ = cv2.Rodrigues(rvec)
    H = K @ np.column_stack([R[:, 0], R[:, 1], tvec.ravel()]) @ board_to_world(cb, square_m)
    # render 4x super-sampled, then area-average down (no aliasing bias in the corners);
    # pixel centres: x_big = 4 x + 1.5
    ss = 4
    S = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1]], np.float64)
    big = (size[0] * ss, size[1] * ss)
    out = cv2.warpPerspective(img, S @ H, big, borderValue=128, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(img.shape, 255, np.uint8), S @ H, big)
    out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    out = np.where(mask > 0, out, 110).astype(np.uint8)
    if occlude is not None:
        x0, y0, x1, y1 = occlude
        out[y0:y1, x0:x1] = 60
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    rng = np.random.default_rng(seed)
    out = np.clip(out + rng.normal(0, 2.0, out.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def test_corner_ids_match_opencv_board_layout():
    cb = charuco_cb(5, 4, 55.0)
    ref = np.asarray(ch.make_board(cb).getChessboardCorners(), float).reshape(-1, 3)
    ids = np.arange(len(ref))
    np.testing.assert_allclose(ch.board_points(cb, ids), ref - ref[0], atol=1e-9)
    w = ch.world_points(cb, ids, 55.0)
    assert np.allclose(w[0], 0) and np.allclose(w[1], [0, 55.0, 0]) and np.allclose(w[4], [55.0, 0, 0])


def test_detect_full_and_partial_board():
    cb = charuco_cb()
    K = make_K(1280, 720, 80)
    rvec, tvec = look_at((0.1, 0.05, 0.6), (0.1, 0.07, 0.0))
    full = ch.detect_charuco(render(cb, 0.035, rvec, tvec, K), cb)
    assert full.ok and len(full.ids) == ch.n_corners(cb) == 24
    # true pixel positions
    proj, _ = cv2.projectPoints(ch.world_points(cb, full.ids, 0.035), rvec, tvec, K, None)
    err = np.linalg.norm(proj.reshape(-1, 2) - full.points, axis=1)
    assert np.median(err) < 0.5
    # cover a third of the board: still most of the corners, each with its id
    x0 = int(full.points[:, 0].min())
    x1 = int(x0 + 0.35 * (full.points[:, 0].max() - x0))
    part = ch.detect_charuco(render(cb, 0.035, rvec, tvec, K,
                                    occlude=(x0 - 40, 0, x1, 720)), cb)
    assert part.ok and 8 <= len(part.ids) < 24
    proj, _ = cv2.projectPoints(ch.world_points(cb, part.ids, 0.035), rvec, tvec, K, None)
    assert np.median(np.linalg.norm(proj.reshape(-1, 2) - part.points, axis=1)) < 0.5


def _intrinsic_views(cb, K, n=16, seed=1):
    rng = np.random.default_rng(seed)
    views = []
    for k in range(n):
        target = np.array([0.105, 0.07, 0.0]) + rng.normal(0, 0.03, 3) * [1, 1, 0]
        d = rng.uniform(0.45, 0.8)
        az, el = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(50, 80))
        pos = target + d * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        rvec, tvec = look_at(pos, target, up=(np.cos(az + 1.3), np.sin(az + 1.3), 0))
        occ = None
        if k % 4 == 3:  # some partly covered views
            occ = (0, 0, 640, 360)
        views.append(render(cb, 0.035, rvec, tvec, K, occlude=occ, seed=k))
    return views


def test_intrinsics_from_charuco_views(tmp_path):
    from poseassess.core.calibration.intrinsic import calibrate_intrinsic_camera
    cb = charuco_cb()
    K = make_K(1280, 720, 80)
    for k, im in enumerate(_intrinsic_views(cb, K)):
        cv2.imwrite(str(tmp_path / f"{k:03d}.png"), im)
    logs = []
    res = calibrate_intrinsic_camera(tmp_path, cb.corners_nb, cb.square_size, board=cb,
                                     progress=logs.append)
    assert res.frames_used >= 12
    assert abs(res.K[0, 0] - K[0, 0]) / K[0, 0] < 0.01
    assert abs(res.K[0, 2] - K[0, 2]) < 8 and abs(res.K[1, 2] - K[1, 2]) < 8
    assert res.rms_error < 0.5
    assert np.isfinite(res.fx_spread) and res.fx_spread < 0.05 and not res.warnings


def test_stability_check_flags_degenerate_views():
    """Fronto-parallel views at one distance cannot separate focal length from distance:
    the check must say so."""
    from poseassess.core.calibration.intrinsic import stability_check
    cb = charuco_cb()
    K = make_K(1280, 720, 80)
    rng = np.random.default_rng(3)
    obj, img = [], []
    ids = np.arange(24)
    for k in range(10):
        rvec, tvec = look_at((0.1 + rng.normal(0, 0.03), 0.07 + rng.normal(0, 0.03), 0.6),
                             (0.1, 0.07, 0.0), up=(1, 0.0, 0))
        p, _ = cv2.projectPoints(ch.world_points(cb, ids, 35.0), rvec, tvec * 1000, K, None)
        obj.append(ch.board_points(cb, ids).astype(np.float32))
        img.append((p.reshape(-1, 1, 2) + rng.normal(0, 0.3, (24, 1, 2))).astype(np.float32))
    _rms, K1, _d, _r, _t = cv2.calibrateCamera(obj, img, (1280, 720), None, None)
    _cv, spread = stability_check(obj, img, (1280, 720), K1)
    assert spread > 0.05


def _make_project(tmp_path, n_cams=2, separate=True):
    cfg = ProjectConfig(name="t", num_cameras=n_cams)
    cfg.checkerboard = charuco_cb(7, 5, 35.0)
    cfg.separate_extrinsic_board = separate
    cfg.extrinsic_board = charuco_cb(4, 3, 90.0)
    return Project(tmp_path / "proj", cfg).create()


def test_project_config_roundtrip(tmp_path):
    p = _make_project(tmp_path)
    q = Project.load(p.root)
    assert q.config.checkerboard.is_charuco and q.config.checkerboard.squares == (7, 5)
    assert q.config.separate_extrinsic_board
    eb = q.config.extrinsic_cb()
    assert eb.is_charuco and eb.squares == (4, 3) and eb.square_size == 90.0
    assert eb.marker_mm == pytest.approx(67.5) and eb.aruco_dict == "DICT_4X4_50"


@pytest.mark.parametrize("occlude_cam2", [False, True])
def test_extrinsics_origin_fixed_by_ids(tmp_path, occlude_cam2):
    from types import SimpleNamespace
    from poseassess.core.calibration.orchestrator import (
        assess_project_calibration, auto_detect_extrinsic_corners, solve_project_extrinsics)
    p = _make_project(tmp_path)
    eb = p.config.extrinsic_cb()
    K = make_K(1280, 720, 80)
    centre = (0.09, 0.135, 0.0)
    poses = [look_at((-1.2, -0.6, 1.4), centre), look_at((1.4, 1.1, 1.2), centre)]
    if occlude_cam2:  # a partly hidden board needs to be seen larger
        poses[1] = look_at((0.8, 0.7, 0.7), centre)
    intr = {}
    for i, (rvec, tvec) in enumerate(poses, start=1):
        occ = None
        if occlude_cam2 and i == 2:
            # hide corner 0 in cam 2: the other ids still give the same origin
            pr, _ = cv2.projectPoints(ch.world_points(eb, [0], 0.09), rvec, tvec, K, None)
            x, y = pr.ravel().astype(int)
            occ = (x - 12, y - 12, x + 12, y + 12)
        for k in range(3):
            cv2.imwrite(str(p.extrinsic_cam_dir(i) / f"f{k}.jpg"),
                        render(eb, 0.09, rvec, tvec, K, occlude=occ, seed=10 * i + k))
        r = auto_detect_extrinsic_corners(p, i, save=True)
        assert r.ok and r.origin_confident, r.message
        data = json.loads(p.extrinsic_points_file(i).read_text())
        assert len(data["ids"]) == len(data["points"]) >= 4
        assert data["meta"]["origin_confirmed"] is True
        intr[i] = SimpleNamespace(K=K, dist=np.zeros((1, 5)))
    extr, _c, ids = solve_project_extrinsics(p, intr)
    assert ids is not None
    for res, (rvec, tvec) in zip(extr, poses):
        R_true, _ = cv2.Rodrigues(rvec)
        c_true = (-R_true.T @ tvec).ravel()
        c_est = (-res.R.T @ res.T).ravel()
        # metres, same world frame (one view of a 6-corner board ~2 m away)
        assert np.linalg.norm(c_est - c_true) < 0.03
        assert c_est[2] > 0                                     # Z up, towards the cameras
    rep = assess_project_calibration(p, outcome=SimpleNamespace(
        intrinsics=[SimpleNamespace(camera_index=i, K=K, dist=np.zeros((1, 5))) for i in intr]))
    assert rep.level == "green", rep.summary_lines()
    assert rep.spacing_pct is not None and rep.spacing_pct < 1.0


def test_checkerboard_projects_unchanged(tmp_path):
    """Projects without ChArUco keep the old board (extrinsic_cb is the checkerboard)."""
    cfg = ProjectConfig(name="t", num_cameras=2)
    p = Project(tmp_path / "p", cfg).create()
    q = Project.load(p.root)
    assert not q.config.checkerboard.is_charuco
    assert q.config.extrinsic_cb() is q.config.checkerboard


@pytest.mark.parametrize("flip", ["none", "rot180", "mirror_rows", "mirror_cols"])
def test_four_corner_mode_finds_ids_on_small_board(flip):
    """Board too small for the marker decoder: 4 clicks -> grid -> ids from the pattern."""
    from poseassess.core.calibration.board_detect import corners_from_outer4
    cb = charuco_cb()
    K = make_K(640, 480, 70)
    rvec, tvec = look_at((0.35, -0.25, 0.75), (0.1, 0.07, 0.0))   # ~150 px wide, tilted
    img = render(cb, 0.035, rvec, tvec, K, size=(640, 480), blur=1.2)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    ids_all = np.arange(ch.n_corners(cb))
    true, _ = cv2.projectPoints(ch.world_points(cb, ids_all, 0.035), rvec, tvec, K, None)
    true = true.reshape(4, 6, 2)
    outer = np.array([true[0, 0], true[0, -1], true[-1, -1], true[-1, 0]])
    clicks = outer[[2, 0, 3, 1]] + np.random.default_rng(3).normal(0, 1.5, (4, 2))
    grid = corners_from_outer4(gray, cb.corners_nb, clicks).reshape(4, 6, 2)
    grid = {"none": grid, "rot180": grid[::-1, ::-1], "mirror_rows": grid[::-1],
            "mirror_cols": grid[:, ::-1]}[flip]
    pts, ids, score, margin = ch.ids_from_grid(gray, grid.reshape(-1, 2), cb)
    err = np.linalg.norm(pts - true.reshape(-1, 2), axis=1)
    assert np.median(err) < 0.5, (score, margin)
    assert margin > 0.03
