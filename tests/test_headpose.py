"""Live head pose (core.realtime.headpose) and the head avatar panel."""
from __future__ import annotations

import csv

import numpy as np
import pytest

from poseassess.core.realtime import headpose as hp
from poseassess.core.realtime.avatar import HeadAvatar, render_head_panel
from poseassess.core.realtime.skeleton import IDX


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    """R = Rz(yaw) Ry(-pitch) Rx(roll) (degrees): the convention of ``euler_zyx``."""
    y, p, r = np.radians([yaw, -pitch, roll])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return Rz @ Ry @ Rx


def head_points(R, c, drop=()):
    """HALPE_26 array with the average head model turned by R (head -> world) at c."""
    X = np.full((26, 3), np.nan)
    for name, v in hp.HEAD_MODEL.items():
        if name not in drop:
            X[hp.HEAD_IDX[name]] = c + R @ np.asarray(v, float)
    return X


def test_head_frame_recovers_the_rotation_with_every_point_combination():
    R0 = rot(30, 10, -5)
    c0 = np.array([0.2, 1.5, 1.6])
    for drop in ((), ("lear",), ("top",), ("lear", "top")):
        hf = hp.head_frame(head_points(R0, c0, drop))
        assert hf is not None, drop
        assert hp.rot_angle_deg(hf["R"], R0) < 1e-6, drop
        np.testing.assert_allclose(hf["center"], c0, atol=1e-9)
        assert not hf["flipped"]
    assert hp.head_frame(head_points(R0, c0, ("lear", "leye"))) is None
    assert hp.head_frame(np.full((26, 3), np.nan)) is None


def test_swapped_left_right_labels_are_detected():
    R0 = rot(-20, 0, 0)
    X = head_points(R0, np.zeros(3))
    for a, b in (("LEar", "REar"), ("LEye", "REye")):
        X[[IDX[a], IDX[b]]] = X[[IDX[b], IDX[a]]]
    hf = hp.head_frame(X)
    assert hf is not None and hf["flipped"]
    assert hp.rot_angle_deg(hf["R"], R0) < 1e-6


def test_euler_and_quaternions():
    for ypr in ((0, 0, 0), (35, -12, 7), (-80, 40, -20)):
        R = rot(*ypr)
        np.testing.assert_allclose(hp.euler_zyx(R), ypr, atol=1e-9)
        q = hp.rot_to_quat(R)
        np.testing.assert_allclose(hp.quat_to_rot(q), R, atol=1e-9)
    assert hp.rot_angle_deg(rot(10), rot(40)) == pytest.approx(30)


def test_reference_faces_camera_one_and_zeroing():
    # camera 1 at y = -3 looking along +y: "facing camera 1" = forward -y
    ref = hp.world_head_ref([0, 0, 1], cam_forward=[0, 1, 0])
    np.testing.assert_allclose(ref[:, 0], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(ref[:, 2], [0, 0, 1], atol=1e-12)
    tr = hp.HeadPoseTracker(ref, min_cutoff=1e3, beta=0.0)  # (almost) no smoothing
    c = np.array([0.0, 0.0, 1.6])
    t = 0.0
    for _ in range(5):
        head = tr.update(head_points(ref, c), t)
        t += 0.04
    assert head["valid"]
    np.testing.assert_allclose(head["ypr"], (0, 0, 0), atol=1e-6)
    for _ in range(5):  # turn the head 25 deg to the left, look up 10 deg
        head = tr.update(head_points(ref @ rot(25, 10, 0), c), t)
        t += 0.04
    np.testing.assert_allclose(head["ypr"], (25, 10, 0), atol=1e-3)
    assert tr.zero() and tr.zeroed
    head = tr.update(head_points(ref @ rot(25, 10, 0), c), t)
    np.testing.assert_allclose(head["ypr"], (0, 0, 0), atol=1e-3)
    tr.reset_zero()
    head = tr.update(head_points(ref @ rot(25, 10, 0), c), t + 0.04)
    np.testing.assert_allclose(head["ypr"], (25, 10, 0), atol=1e-3)


def test_single_frame_jumps_are_rejected_and_missing_heads_are_invalid():
    ref = hp.world_head_ref([0, 0, 1], [0, 1, 0])
    tr = hp.HeadPoseTracker(ref, min_cutoff=1e3, beta=0.0)
    c = np.array([0.0, 0.0, 1.6])
    assert tr.update(head_points(ref, c), 0.0)["valid"]
    assert not tr.update(head_points(ref @ rot(120), c), 0.04)["valid"]   # jump: rejected
    assert tr.update(head_points(ref, c), 0.08)["valid"]
    assert not tr.update(None, 0.12)["valid"]
    assert not tr.update(np.full((26, 3), np.nan), 0.16)["valid"]
    assert not tr.zero() or tr.last["valid"]


def test_head_csv(tmp_path):
    ref = hp.world_head_ref([0, 0, 1], [0, 1, 0])
    tr = hp.HeadPoseTracker(ref)
    w = hp.HeadCsvWriter(tmp_path / "s" / "head_pose.csv")
    w.write(0, 0.0, tr.update(head_points(ref, np.zeros(3)), 0.0), False)
    w.write(1, 0.04, tr.update(None, 0.04), False)
    w.close()
    rows = list(csv.reader(open(tmp_path / "s" / "head_pose.csv", encoding="utf-8")))
    assert rows[0] == hp.HEAD_CSV_HEADER and len(rows) == 3
    assert rows[1][2] == "1" and rows[1][3] == "cam1" and float(rows[1][7]) == 0.0
    assert rows[2][2] == "0" and rows[2][7] == ""
    assert len(rows[1]) == len(hp.HEAD_CSV_HEADER) == len(rows[2])


def test_project_head_axes_into_a_live_frame():
    from poseassess.core.realtime.calib import LiveCamera

    # camera at the origin looking along +z (world = camera frame), calibrated at 1280x720
    K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
    cam = LiveCamera("cam01", (1280, 720), K, np.zeros(5), np.eye(3), np.zeros(3))
    head = dict(valid=True, center=np.array([0.0, 0.0, 2.0]), R=np.eye(3))
    px = hp.project_head_axes(head, cam, (640, 360))   # live at half the size
    np.testing.assert_allclose(px[0], [320, 180], atol=1e-6)
    np.testing.assert_allclose(px[1], [320 + 0.12 / 2.0 * 500, 180], atol=1e-6)
    head["center"] = np.array([0.0, 0.0, -1.0])        # behind the camera
    assert hp.project_head_axes(head, cam, (640, 360)) is None
    assert hp.project_head_axes(None, cam, (640, 360)) is None


def test_avatar_panel():
    av = HeadAvatar()
    head = dict(valid=True, R_rel=np.eye(3), ypr=(0.0, 0.0, 0.0))
    img, R = render_head_panel(av, head, zeroed=False, size=200)
    assert img.shape == (200, 200, 3) and img.dtype == np.uint8
    skin = np.all(np.abs(img.astype(int) - (150, 185, 235)) < 60, axis=2)
    assert skin.sum() > 1500                       # a face is drawn
    grey, _ = render_head_panel(av, None, zeroed=True, size=200, last_R=R)
    assert np.all(np.abs(grey.astype(int) - (150, 185, 235)) < 25, axis=2).sum() < 50
