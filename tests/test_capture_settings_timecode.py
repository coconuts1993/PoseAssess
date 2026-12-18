"""The "Time code in the videos" switch of 3b. Capture: stored in wii/capture.json and handed
to every camera stream (``CameraStream.timecode``) when the cameras open and when a take
starts."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from poseassess.core.capture.session import CaptureSession
from poseassess.core.capture.settings import (CaptureSettings, load_capture_settings,
                                              save_capture_settings)
from poseassess.core.project import Project, ProjectConfig


def _project(tmp_path, n=2):
    return Project(tmp_path / "proj", ProjectConfig(name="t", num_cameras=n)).create()


def test_timecode_setting_roundtrip(tmp_path):
    p = _project(tmp_path)
    s = load_capture_settings(p)
    assert s.timecode is True                                 # on by default
    s.timecode = False
    path = save_capture_settings(p, s)
    assert json.loads(path.read_text(encoding="utf-8"))["timecode"] is False
    assert load_capture_settings(p).timecode is False
    assert CaptureSettings.from_dict({}).timecode is True     # capture.json from before


class FakeStream:
    """A running camera that remembers the time-code switch when its recording starts."""

    def __init__(self, name):
        self.name, self.source, self.fps = name, 0, 30.0
        self.running = True
        self.timecode = None
        self.seen = None
        self.dropped_frames = 0
        self.error = None

    def latest(self):
        return SimpleNamespace(image=np.zeros((48, 64, 3), np.uint8), t=0.0, index=0)

    def frame_age(self, now=None):
        return 0.0

    def start_recording(self, video_path, clock_offset_unix=None, t0=None):
        self.seen = self.timecode
        return video_path

    def stop_recording(self):
        pass


@pytest.mark.parametrize("on", [True, False])
def test_streams_get_the_switch(tmp_path, on):
    p = _project(tmp_path)
    s = load_capture_settings(p)
    s.timecode = on
    session = CaptureSession(p, s)
    new = session.begin_open()                    # streams to open, not started
    assert set(new) == {"cam01", "cam02"}
    assert all(st.timecode is on for st in new.values())
    # a take uses the switch as it is when the take starts
    session.streams = {c: FakeStream(c) for c in ("cam01", "cam02")}
    s.timecode = not on
    folder = session.start_recording()
    try:
        assert all(st.seen is (not on) for st in session.streams.values())
    finally:
        session.stop_recording()
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert meta["capture"]["settings"]["timecode"] is (not on)
