"""Auto record (timer / person trigger) and camera device helpers of 3b. Capture."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np

from poseassess.core.capture import autorecord as ar
from poseassess.core.capture import devices as dv
from poseassess.core.capture.settings import (AUTO_DEFAULTS, CaptureSettings, auto_settings)


# ------------------------------------------------------------------ TimedTake
def test_timed_take_countdown_then_fixed_length():
    t = ar.TimedTake(countdown_s=3, duration_s=5, now=100.0)
    assert t.update(101.0, recording=False) is None
    assert t.status(101.0) == ("countdown", 2.0)
    assert t.update(103.0, recording=False) == ar.START
    t.started(103.0)
    assert t.update(107.9, recording=True) is None
    assert t.status(105.0) == ("recording", 3.0)
    assert t.update(108.0, recording=True) == ar.STOP
    assert t.done and t.update(109.0, recording=False) is None


def test_timed_take_without_length_runs_until_stopped_by_hand():
    t = ar.TimedTake(countdown_s=0, duration_s=0, now=0.0)
    assert t.update(0.0, recording=False) == ar.START
    t.started(0.0)
    assert t.update(1000.0, recording=True) is None
    assert t.status(1000.0) == ("recording", None)
    assert t.update(1001.0, recording=False) is None  # stopped by hand
    assert t.done


# ------------------------------------------------------------- PresenceTrigger
def test_presence_needs_a_continuous_person_before_starting():
    p = ar.PresenceTrigger(start_hold_s=0.5, stop_hold_s=2.0, min_take_s=1.0)
    assert p.update(0.0, True, recording=False) is None
    assert p.update(0.25, False, recording=False) is None  # one miss restarts the wait
    assert p.update(0.5, True, recording=False) is None
    assert p.update(0.75, None, recording=False) is None   # no new result: keep waiting
    assert p.update(1.0, True, recording=False) == ar.START
    p.started(1.0)
    assert p.takes == 1


def test_presence_stops_when_nobody_is_seen_and_restarts_on_the_next_visit():
    p = ar.PresenceTrigger(start_hold_s=0.0, stop_hold_s=2.0, min_take_s=1.0)
    assert p.update(0.0, True, recording=False) == ar.START
    p.started(0.0)
    for t in np.arange(0.25, 5.0, 0.25):
        assert p.update(float(t), True, recording=True) is None
    assert p.update(5.5, False, recording=True) is None
    assert p.update(6.7, None, recording=True) is None     # last seen at 4.75
    assert p.update(6.75, False, recording=True) == ar.STOP  # nobody for 2.0 s
    assert p.update(7.0, False, recording=False) is None
    assert p.update(9.0, True, recording=False) == ar.START  # next visit -> next take


def test_presence_lost_camera_ends_the_take_and_min_length_is_kept():
    p = ar.PresenceTrigger(start_hold_s=0.0, stop_hold_s=0.5, min_take_s=3.0)
    assert p.update(0.0, True, recording=False) == ar.START
    p.started(0.0)
    assert p.update(1.0, None, recording=True) is None  # nobody for 1 s, but take < 3 s
    assert p.update(3.0, None, recording=True) == ar.STOP


def test_presence_max_length_splits_a_long_visit():
    p = ar.PresenceTrigger(start_hold_s=0.5, stop_hold_s=2.0, min_take_s=0.0, max_take_s=10)
    assert p.update(0.0, True, recording=False) is None
    assert p.update(0.5, True, recording=False) == ar.START
    p.started(0.5)
    assert p.update(10.5, True, recording=True) == ar.STOP
    assert p.update(10.6, True, recording=False) is None    # waits start_hold_s again
    assert p.update(11.1, True, recording=False) == ar.START


# ------------------------------------------------------------------ detections
def test_person_boxes_scales_and_filters():
    out = np.array([[[10, 20, 50, 220, 0.9],      # tall, confident -> kept
                     [10, 20, 50, 40, 0.95],      # too small (20 px of 400 * 0.5 = 200)
                     [60, 20, 90, 230, 0.3]]],    # low score
                   np.float32)
    boxes = ar.person_boxes(out, ratio=0.5, shape=(400, 600, 3), score_thr=0.5, min_height=0.15)
    assert boxes.shape == (1, 5)
    np.testing.assert_allclose(boxes[0], [20, 40, 100, 440, 0.9], rtol=1e-6)
    assert ar.person_boxes(np.zeros((1, 0, 5)), 1.0, (10, 10)).shape == (0, 5)


def test_detector_thread_reports_new_frames_only():
    frames = [SimpleNamespace(t=1.0, image=np.zeros((8, 8, 3), np.uint8))]
    calls = []

    def detector(img):
        calls.append(img.shape)
        return np.array([[0, 0, 4, 8, 0.9]], np.float32)

    th = ar.DetectorThread(lambda: frames[-1], lambda: detector, rate_hz=50).start()
    try:
        deadline = time.monotonic() + 5
        while th.result() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        seq, _, boxes = th.result()
        assert th.ready and th.error is None and boxes.shape == (1, 5)
        time.sleep(0.15)
        assert th.result()[0] == seq and len(calls) == 1   # same frame: not processed again
        frames.append(SimpleNamespace(t=2.0, image=frames[0].image))
        while th.result()[0] == seq and time.monotonic() < deadline:
            time.sleep(0.01)
        assert th.result()[0] == seq + 1
    finally:
        th.stop()
    assert not th.alive


def test_detector_thread_reports_a_model_that_cannot_load():
    def broken():
        raise FileNotFoundError("no model")

    th = ar.DetectorThread(lambda: None, broken).start()
    th._thread.join(5)
    assert not th.ready and "FileNotFoundError" in th.error


# --------------------------------------------------------------------- devices
FFMPEG_NEW = """\
[dshow @ 000001d2] "HD Webcam" (video)
[dshow @ 000001d2]   Alternative name "@device_pnp_\\\\?\\usb#vid_13d3&pid_56ff"
[dshow @ 000001d2] "Logi C270 HD WebCam" (video)
[dshow @ 000001d2]   Alternative name "@device_pnp_\\\\?\\usb#vid_046d&pid_0825"
[dshow @ 000001d2] "OBS Virtual Camera" (none)
[dshow @ 000001d2] "OBS Virtual Camera" (video)
[dshow @ 000001d2] "Microphone (Realtek(R) Audio)" (audio)
dummy: Immediate exit requested
"""

FFMPEG_OLD = """\
[dshow @ 0000] DirectShow video devices (some may be both video and audio devices)
[dshow @ 0000]  "Integrated Camera"
[dshow @ 0000]     Alternative name "@device_pnp_x"
[dshow @ 0000]  "NDI Webcam Video 1"
[dshow @ 0000] DirectShow audio devices
[dshow @ 0000]  "Microphone Array"
"""


def test_parse_dshow_device_lists():
    assert dv.parse_dshow_devices(FFMPEG_NEW) == ["HD Webcam", "Logi C270 HD WebCam",
                                                  "OBS Virtual Camera"]
    assert dv.parse_dshow_devices(FFMPEG_OLD) == ["Integrated Camera", "NDI Webcam Video 1"]
    assert dv.parse_dshow_devices("") == []


def test_virtual_camera_names():
    for name in ("OBS Virtual Camera", "NDI Webcam Video 1", "Snap Camera", "ManyCam Virtual "
                 "Webcam", "NVIDIA Broadcast", "e2eSoft VCam", "XSplit VCam"):
        assert dv.is_virtual(name), name
    for name in ("HD Webcam", "Logi C270 HD WebCam", "Integrated Camera", "", None,
                 "Microsoft LifeCam Studio", "Absolute Camera"):
        assert not dv.is_virtual(name), name


def test_describe_adds_names_by_index():
    found = [{"index": 0, "width": 1280, "height": 720, "fps": 30.0},
             {"index": 2, "width": 1920, "height": 1080, "fps": None},
             {"index": 5, "width": 640, "height": 480, "fps": None}]
    d = dv.describe(found, ["HD Webcam", "Logi C270", "OBS Virtual Camera"])
    assert [(x["name"], x["virtual"]) for x in d] == [("HD Webcam", False),
                                                      ("OBS Virtual Camera", True), ("", False)]
    assert "name" not in found[0]


def test_assign_devices_keeps_calibrated_cameras():
    cams = ["cam01", "cam02", "cam03"]
    # cam02 already uses device 0, cam01 a test video: cam01 gets the next free device
    got = dv.assign_devices(cams, {"cam01": "test.mp4", "cam02": 0, "cam03": 7}, [0, 1, 3])
    assert got == {"cam01": 1, "cam02": 0, "cam03": 3}
    # fewer devices than cameras: the rest get None (disabled)
    assert dv.assign_devices(cams, {"cam01": 0, "cam02": 0}, [0]) == \
        {"cam01": 0, "cam02": None, "cam03": None}
    assert dv.assign_devices(["cam01"], {"cam01": True}, [1]) == {"cam01": 1}


# -------------------------------------------------------------------- settings
def test_auto_settings_round_trip_and_validation():
    s = CaptureSettings()
    assert s.auto == AUTO_DEFAULTS
    s.auto = {"mode": "person", "watch": "cam02", "stop_hold_s": 3, "countdown_s": -1,
              "bogus": 1}
    d = json.loads(json.dumps(s.to_dict()))
    back = CaptureSettings.from_dict(d)
    assert back.auto["mode"] == "person" and back.auto["watch"] == "cam02"
    assert back.auto["stop_hold_s"] == 3.0
    assert back.auto["countdown_s"] == AUTO_DEFAULTS["countdown_s"]  # invalid -> default
    assert "bogus" not in back.auto
    assert auto_settings({"mode": "dance"})["mode"] == "manual"
    assert CaptureSettings.from_dict({}).auto == AUTO_DEFAULTS
