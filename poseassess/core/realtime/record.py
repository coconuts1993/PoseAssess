"""Per-result processing of "3c. Live 3D": head pose and recordings (``RealtimeEngine``'s
``on_result`` hook, so every result is handled on the engine thread, none is skipped).

A recording is one folder ``live/session_<time>/`` (same files as tools/stereo_mocap)::

    camNN_2d.csv         2D keypoints per camera: pixels x, y, score (HALPE_26)
    points3d.csv / .trc  3D keypoints (m, smoothed, Calib.toml world frame; .trc written at stop)
    angles.csv           the geometric angles shown on the page (deg)
    head_pose.csv        head centre (ear midpoint, m), yaw / pitch / roll (deg, vs the
                         reference), quaternion w x y z and R00..R22 (head -> world, columns
                         forward / left / up); empty when no head
    Calib.toml, info.txt
"""
from __future__ import annotations

import csv
import logging
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from .angles import ANGLE_ORDER
from .headpose import HeadCsvWriter, HeadPoseTracker
from .skeleton import HALPE26

log = logging.getLogger(__name__)


def _num(v, k: int = 5):
    return "" if v is None or not np.isfinite(v) else round(float(v), k)


class LiveRecorder:
    """Writes one recording folder; :meth:`add` (engine thread) and :meth:`close` (GUI thread)
    are serialised, results after :meth:`close` are ignored."""

    def __init__(self, folder: str | Path, cams: list[str], calib_path: str | Path | None = None,
                 has3d: bool = True):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cams = list(cams)
        self.has3d = bool(has3d)
        self._lock = threading.Lock()
        self._closed = False
        self._files = []
        self.frames = 0
        self.t0: float | None = None
        self._trc_rows: list[tuple[float, np.ndarray]] = []
        self._w2d = []
        for cam in self.cams:
            f = self._open(f"{cam}_2d.csv")
            w = csv.writer(f)
            w.writerow(["frame", "time_s"] + [f"{n}_{s}" for n in HALPE26
                                              for s in ("x", "y", "score")])
            self._w2d.append(w)
        self._w3d = self._wang = self._head = None
        if self.has3d:
            self._w3d = csv.writer(self._open("points3d.csv"))
            self._w3d.writerow(["frame", "time_s"] + [f"{n}_{a}" for n in HALPE26 for a in "XYZ"])
            self._wang = csv.writer(self._open("angles.csv"))
            self._wang.writerow(["frame", "time_s"] + list(ANGLE_ORDER))
            self._head = HeadCsvWriter(self.dir / "head_pose.csv")
            if calib_path is not None and Path(calib_path).exists():
                shutil.copy(calib_path, self.dir / "Calib.toml")
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")

    def _open(self, name: str):
        f = open(self.dir / name, "w", newline="", encoding="utf-8")
        self._files.append(f)
        return f

    @property
    def elapsed_s(self) -> float:
        return 0.0 if self.t0 is None or not self._trc_rows else self._trc_rows[-1][0]

    def add(self, r, head: dict | None = None, zeroed: bool = False) -> None:
        """One ``LiveResult`` (+ its head pose)."""
        with self._lock:
            if self._closed:
                return
            t = float(np.mean(r.t_frames))
            if self.t0 is None:
                self.t0 = t
            tt = round(t - self.t0, 4)
            n = self.frames
            for w, k, s in zip(self._w2d, r.kpts2d, r.scores):
                vals = np.column_stack([k, s]).ravel()
                w.writerow([n, tt] + [_num(v, 3) for v in vals])
            if self.has3d:
                X = r.X if r.X is not None else np.full((len(HALPE26), 3), np.nan)
                self._w3d.writerow([n, tt] + [_num(v) for v in X.ravel()])
                self._wang.writerow([n, tt] + [_num(r.angles.get(a, np.nan), 2)
                                               for a in ANGLE_ORDER])
                self._head.write(n, tt, head, zeroed)
                self._trc_rows.append((tt, np.array(X, dtype=float, copy=True)))
            self.frames += 1

    def close(self) -> Path:
        with self._lock:
            if self._closed:
                return self.dir
            self._closed = True
            for f in self._files:
                f.close()
            if self._head is not None:
                self._head.close()
            if self.has3d and len(self._trc_rows) > 1:
                self._write_trc()
            with open(self.dir / "info.txt", "w", encoding="utf-8") as f:
                f.write(f"start = {self.started}\nend = {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"cameras = {', '.join(self.cams)}\nframes = {self.frames}\n"
                        "keypoints = HALPE_26\n"
                        "2D: pixels of the live frames; 3D: metres, Calib.toml world frame\n"
                        "head_pose.csv: centre = ear midpoint (m); yaw+ = turned left, pitch+ = "
                        "head up, roll+ = tilted to the right shoulder; ref cam1 = facing "
                        "cam01, zeroed = the pose when 'Zero head' was clicked; R columns = "
                        "head forward / left / up in the world frame\n")
        return self.dir

    def _write_trc(self) -> None:
        ts = np.array([t for t, _ in self._trc_rows])
        rate = (len(ts) - 1) / max(float(ts[-1] - ts[0]), 1e-6)
        path = self.dir / "points3d.trc"
        nm = len(HALPE26)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"PathFileType\t4\t(X/Y/Z)\t{path.name}\n")
            f.write("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\t"
                    "OrigDataStartFrame\tOrigNumFrames\n")
            f.write(f"{rate:.2f}\t{rate:.2f}\t{len(ts)}\t{nm}\tm\t{rate:.2f}\t1\t{len(ts)}\n")
            f.write("Frame#\tTime\t" + "\t\t\t".join(HALPE26) + "\n")
            f.write("\t\t" + "\t".join(f"X{i + 1}\tY{i + 1}\tZ{i + 1}" for i in range(nm))
                    + "\n\n")
            for i, (t, X) in enumerate(self._trc_rows):
                vals = "\t".join("" if not np.isfinite(v) else f"{v:.5f}" for v in X.ravel())
                f.write(f"{i + 1}\t{t:.4f}\t{vals}\n")


class LiveProcessor:
    """``on_result`` hook: head pose for every 3D result (``r.head``) and the rows of the
    running recording. A failure here is logged, never stops the live view."""

    def __init__(self, tracker: HeadPoseTracker | None = None):
        self.tracker = tracker
        self.recorder: LiveRecorder | None = None
        self.error: str | None = None

    def __call__(self, r) -> None:
        try:
            head = None
            if self.tracker is not None and r.X is not None:
                head = self.tracker.update(r.X, float(np.mean(r.t_frames)))
            r.head = head
            rec = self.recorder
            if rec is not None:
                rec.add(r, head, bool(self.tracker and self.tracker.zeroed))
        except Exception as e:  # noqa: BLE001
            if self.error is None:
                log.exception("live head pose / recording failed")
            self.error = f"{type(e).__name__}: {e}"
