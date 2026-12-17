"""Recording and per-result head pose of "3c. Live 3D" (core.realtime.record)."""
from __future__ import annotations

import csv

import numpy as np

from poseassess.core.realtime import headpose as hp
from poseassess.core.realtime.engine import LiveResult
from poseassess.core.realtime.record import LiveProcessor, LiveRecorder


def _result(seq, t, X):
    kp = np.tile(np.arange(26, dtype=float)[:, None], (2, 1, 2))  # (2 cams, 26, 2)
    r = LiveResult(seq, [t, t + 0.01], t + 0.03, [(1280, 720)] * 2, kp, np.full((2, 26), 0.9))
    r.X = X
    r.angles = {"RKnee": 10.0}
    return r


def test_processor_adds_head_pose_and_records_a_session(tmp_path):
    ref = hp.world_head_ref([0, 0, 1], [0, 1, 0])
    X = np.full((26, 3), np.nan)
    for name, v in hp.HEAD_MODEL.items():
        X[hp.HEAD_IDX[name]] = np.array([0, 0, 1.6]) + ref @ np.asarray(v, float)
    calib = tmp_path / "Calib.toml"
    calib.write_text("[cam_01]\nname = \"cam01\"\n")
    proc = LiveProcessor(hp.HeadPoseTracker(ref))
    proc(_result(0, 10.0, X))                       # not recording yet
    rec = proc.recorder = LiveRecorder(tmp_path / "session", ["cam01", "cam02"], calib)
    for i in range(1, 4):
        r = _result(i, 10.0 + i / 25, X if i != 2 else None)
        proc(r)
        assert (r.head is not None and r.head["valid"]) == (i != 2)
    proc.recorder = None
    out = rec.close()
    proc(_result(9, 11.0, X))                       # after close: ignored
    assert proc.error is None and rec.frames == 3
    names = sorted(p.name for p in out.iterdir())
    assert names == ["Calib.toml", "angles.csv", "cam01_2d.csv", "cam02_2d.csv", "head_pose.csv",
                     "info.txt", "points3d.csv", "points3d.trc"]
    head = list(csv.reader(open(out / "head_pose.csv", encoding="utf-8")))
    assert [row[2] for row in head[1:]] == ["1", "0", "1"]
    assert float(head[1][1]) == 0.0 and float(head[3][1]) > 0
    p3 = list(csv.reader(open(out / "points3d.csv", encoding="utf-8")))
    assert len(p3) == 4 and len(p3[1]) == 2 + 26 * 3 and p3[2][2] == ""
    c2d = list(csv.reader(open(out / "cam02_2d.csv", encoding="utf-8")))
    assert len(c2d[1]) == 2 + 26 * 3 and float(c2d[1][2 + 3 * 5]) == 5.0
    trc = (out / "points3d.trc").read_text(encoding="utf-8").splitlines()
    assert trc[0].startswith("PathFileType") and len(trc) == 6 + 3
    ang = list(csv.reader(open(out / "angles.csv", encoding="utf-8")))
    assert ang[0][2:] and float(ang[1][ang[0].index("RKnee")]) == 10.0


def test_processor_never_raises(tmp_path):
    class Broken:
        zeroed = False

        def update(self, X, t):
            raise ValueError("boom")

    proc = LiveProcessor(Broken())
    proc(_result(0, 0.0, np.zeros((26, 3))))
    assert "boom" in proc.error


def test_2d_only_recording(tmp_path):
    rec = LiveRecorder(tmp_path / "s2d", ["cam01"], None, has3d=False)
    r = _result(0, 0.0, None)
    r.kpts2d, r.scores = r.kpts2d[:1], r.scores[:1]
    rec.add(r)
    out = rec.close()
    assert sorted(p.name for p in out.iterdir()) == ["cam01_2d.csv", "info.txt"]
