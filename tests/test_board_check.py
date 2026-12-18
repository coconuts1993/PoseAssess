"""The board in the pictures must be the board of the settings. A ChArUco board while the
board type is still Checkerboard, other columns x rows, another dictionary or first id, or a
second board in view give a message that says what to change, instead of wrong corners
(synthetic views; tests/test_charuco_four_click.py renders them)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from poseassess.core.calibration import charuco as ch
from poseassess.core.project import CheckerboardConfig, Project, ProjectConfig

from synth import make_K, render as render_plain, ring_cameras
from test_charuco_calibration import charuco_cb
from test_charuco_four_click import _view

# cols, rows, square (m), image size, hfov, distance, height, azimuth
V43 = (4, 3, 0.055, (1280, 720), 70, 1.0, 0.8, 0)
V75 = (7, 5, 0.036, (1280, 720), 70, 0.6, 0.5, 0)
PLAIN = CheckerboardConfig(corners_nb=[4, 3], square_size=40.0)


def _gray(v, seed=0):
    return _view(*v, seed=seed)[1]


def _plain_board_image():
    rv, tv = ring_cameras(6, radius=3.0, height=2.0)[0]
    img, _gt = render_plain((5, 8), 0.06, rv, tv, make_K(), blur=0.8, seed=0)
    return img


def test_charuco_board_with_checkerboard_settings():
    chk = ch.check_board(_gray(V43), PLAIN)
    assert (chk.status, chk.kind, chk.dictionary) == ("mismatch", "charuco", "DICT_4X4_50")
    assert chk.ids == (0, 1, 2, 3, 4, 5)
    msg = ch.mismatch_message(chk, PLAIN, "Extrinsic board")
    assert "plain checkerboard" in msg and "Extrinsic board" in msg
    assert "ChArUco (4 x 3 squares, DICT_4X4_50)" in msg


@pytest.mark.parametrize("view, cfg, kind, text", [
    (V75, charuco_cb(4, 3, 55.0), "ids", "7 x 5 squares"),       # 7x5 printed, 4x3 set
    (V43, charuco_cb(7, 5, 36.0), "layout", "4 x 3 squares"),    # 4x3 printed, 7x5 set
    (V43, charuco_cb(3, 4, 55.0), "layout", "Count the squares"),  # columns / rows swapped
    (V43, charuco_cb(4, 3, 55.0, id_offset=10), "ids", "first id 10"),
    (V43, charuco_cb(4, 3, 55.0, aruco_dict="DICT_5X5_50"), "dictionary", "DICT_4X4_50"),
], ids=["7x5-as-4x3", "4x3-as-7x5", "4x3-as-3x4", "first-id", "dictionary"])
def test_other_charuco_board(view, cfg, kind, text):
    gray = _gray(view)
    chk = ch.check_board(gray, cfg)
    assert (chk.status, chk.kind) == ("mismatch", kind)
    msg = ch.board_mismatch([gray], cfg, where="Calibration board")
    assert text in msg and "Calibration board" in msg, msg


@pytest.mark.parametrize("view, cfg", [(V43, charuco_cb(4, 3, 55.0)),
                                       (V75, charuco_cb(7, 5, 36.0))], ids=["4x3", "7x5"])
def test_matching_board_passes(view, cfg):
    gray = _gray(view)
    assert ch.check_board(gray, cfg).status == "ok"
    assert ch.board_mismatch([gray], cfg) == ""


def test_no_markers_says_nothing():
    img = _plain_board_image()
    for cfg in (CheckerboardConfig(corners_nb=[5, 8], square_size=60.0), charuco_cb(4, 3, 55.0)):
        assert ch.check_board(img, cfg).status == "unknown"
        assert ch.board_mismatch([img, None, np.full((480, 640), 128, np.uint8)], cfg) == ""


def test_second_board_in_view():
    """The 7x5 board plus a 4x3 board (same dictionary, ids 0-5 twice): OpenCV's ChArUco
    detection mostly finds nothing then, so it is reported."""
    gray = _gray(V75).copy()
    small = ch.make_board(charuco_cb(4, 3, 55.0)).generateImage((240, 180), marginSize=0,
                                                               borderBits=1)
    gray[20:220, 20:280] = 255
    gray[30:210, 30:270] = small
    chk = ch.check_board(gray, charuco_cb(7, 5, 36.0))
    assert (chk.status, chk.kind) == ("mismatch", "two")
    assert "keep only" in ch.mismatch_message(chk, charuco_cb(7, 5, 36.0))


def test_board_mismatch_goes_by_the_majority():
    good, other = _gray(V43), _gray(V75)
    cfg = charuco_cb(4, 3, 55.0)
    assert ch.board_mismatch([good, good, other], cfg) == ""
    assert ch.board_mismatch([good, other, other], cfg) != ""
    assert ch.board_mismatch([good, good, good, other, other], cfg) == ""  # stops after 3 ok
    assert ch.board_mismatch([other], cfg, max_frames=0) == ""


# ---------------------------------------------------------------- calibration entry points
def _project(tmp_path, board, extrinsic=None):
    cfg = ProjectConfig(name="t", num_cameras=1)
    cfg.checkerboard = board
    if extrinsic is not None:
        cfg.separate_extrinsic_board = True
        cfg.extrinsic_board = extrinsic
    return Project(tmp_path / "proj", cfg).create()


@pytest.mark.parametrize("board, extrinsic, where", [
    (PLAIN, None, "Calibration board"),                              # the user's 12 points
    (charuco_cb(7, 5, 36.0), charuco_cb(7, 5, 36.0), "Extrinsic board"),
], ids=["checkerboard-settings", "7x5-settings"])
def test_auto_detect_refuses_another_board(tmp_path, board, extrinsic, where):
    from poseassess.core.calibration.orchestrator import auto_detect_extrinsic_corners
    p = _project(tmp_path, board, extrinsic)
    cv2.imwrite(str(p.extrinsic_cam_dir(1) / "f0.jpg"), _view(*V43)[1])
    r = auto_detect_extrinsic_corners(p, 1, save=True)
    assert not r.ok and r.wrong_board and r.points is None
    assert where in r.message, r.message
    assert not p.extrinsic_points_file(1).exists()


def test_auto_detect_keeps_working_with_the_right_board(tmp_path):
    from poseassess.core.calibration.orchestrator import auto_detect_extrinsic_corners
    p = _project(tmp_path, charuco_cb(7, 5, 36.0), charuco_cb(4, 3, 55.0))
    cv2.imwrite(str(p.extrinsic_cam_dir(1) / "f0.jpg"), _view(*V43)[1])
    r = auto_detect_extrinsic_corners(p, 1, save=True)
    assert r.ok and not r.wrong_board and len(r.ids) == 6, r.message


def test_intrinsic_extract_and_calibration_refuse_another_board(tmp_path):
    from poseassess.core.calibration.intrinsic import calibrate_intrinsic_camera
    from poseassess.core.calibration.orchestrator import auto_extract_intrinsic_frames
    video = tmp_path / "intr.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (1280, 720))
    assert w.isOpened()
    for k in range(12):
        az = 30 * k
        w.write(_view(7, 5, 0.036, (1280, 720), 70, 0.6, 0.5, az, seed=k)[1][..., None]
                .repeat(3, axis=2))
    w.release()
    out = tmp_path / "frames"
    cfg = charuco_cb(4, 3, 55.0)                       # the 7x5 board is in the video
    with pytest.raises(RuntimeError, match="7 x 5"):
        auto_extract_intrinsic_frames(video, out, cfg.corners_nb, step=1, board=cfg)
    assert not list(out.glob("*.jpg"))
    for k in range(4):
        cv2.imwrite(str(out / f"{k:03d}.png"), _view(7, 5, 0.036, (1280, 720), 70, 0.6, 0.5,
                                                    90 * k, seed=k)[1])
    with pytest.raises(RuntimeError, match="cam03: .*7 x 5"):
        calibrate_intrinsic_camera(out, cfg.corners_nb, cfg.square_size, camera_index=3,
                                   board=cfg)
