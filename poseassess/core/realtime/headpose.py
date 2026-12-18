"""3D head pose from the live HALPE_26 keypoints ("3c. Live 3D"; ported from tools/stereo_mocap).

Head frame (columns, in the Calib.toml world frame, metres): ``R_head = [f l u]`` with
f = forward (nose direction), l = left, u = up; right-handed (f x l = u). Its centre is the
midpoint of the ears.

Angles = ZYX decomposition of ``R_ref^T @ R_head``:

* yaw   about the up axis,    + = head turned to the left
* pitch about the left axis,  + = head up (looking up)
* roll  about the forward axis, + = head tilted towards the right shoulder

``R_ref`` is "facing camera 1 with the head upright" (forward = towards camera 1, projected on
the horizontal plane; up = world up, Z in Calib.toml) until :meth:`HeadPoseTracker.zero` makes
the current pose the reference.

The standard axes are left-right = right ear - left ear and up = head top - ear midpoint. When a
point is missing, a fallback combination is used (eyes instead of ears, neck instead of the head
top); each has a fixed rotation to the standard frame (the eye line sits ~30 deg off the ear
line), which starts from an average head model and is learnt for the person while both are
visible, so switching combinations does not make the angles jump.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .filters import OneEuroFilter
from .skeleton import IDX

HEAD_IDX = dict(nose=IDX["Nose"], leye=IDX["LEye"], reye=IDX["REye"], lear=IDX["LEar"],
                rear=IDX["REar"], top=IDX["Head"], neck=IDX["Neck"])
# (left-right source, up source) in order of preference
HEAD_COMBOS = [("ears", "top"), ("ears", "neck"), ("eyes", "top"), ("eyes", "neck")]
# average head (metres; x forward, y left, z up; origin = ear midpoint), for default offsets
HEAD_MODEL = {"nose": [0.10, 0.0, -0.01], "leye": [0.085, 0.032, 0.025],
              "reye": [0.085, -0.032, 0.025], "lear": [0.0, 0.075, 0.0],
              "rear": [0.0, -0.075, 0.0], "top": [0.0, 0.0, 0.13], "neck": [-0.03, 0.0, -0.15]}
_FLIP_LR = np.diag([-1.0, -1.0, 1.0])  # left/right labels swapped: forward and left flip

HEAD_CSV_HEADER = (["frame", "time_s", "valid", "ref", "cx", "cy", "cz", "yaw_deg", "pitch_deg",
                    "roll_deg", "qw", "qx", "qy", "qz"]
                   + [f"R{i}{j}" for i in range(3) for j in range(3)])


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if np.isfinite(n) and n > 1e-9 else None


def _combo_frame(p: dict, ok: dict, lr: str, ud: str):
    """Raw head frame of one (left-right, up) combination -> ``(R = [f l u], centre)`` or None
    when its points are missing or implausible."""
    if lr == "ears":
        if not (ok["lear"] and ok["rear"]) or \
                not 0.06 < np.linalg.norm(p["rear"] - p["lear"]) < 0.30:
            return None
        right, mid = p["rear"] - p["lear"], (p["rear"] + p["lear"]) / 2
    else:
        if not (ok["leye"] and ok["reye"]) or \
                not 0.03 < np.linalg.norm(p["reye"] - p["leye"]) < 0.12:
            return None
        right, mid = p["reye"] - p["leye"], (p["reye"] + p["leye"]) / 2
    if ud == "top":
        up = _unit(p["top"] - mid) if ok["top"] else None
    else:
        up = _unit(mid - p["neck"]) if ok["neck"] else None
    r = _unit(right)
    if up is None or r is None or abs(float(r @ up)) > 0.7:  # axes < ~45 deg apart: unreliable
        return None
    f = _unit(np.cross(up, r))  # right-handed: forward = up x right
    if f is None:
        return None
    u = np.cross(r, f)          # orthogonalised up
    return np.column_stack([f, -r, u]), mid


def _model_points() -> tuple[dict, dict]:
    p = {k: np.asarray(v, float) for k, v in HEAD_MODEL.items()}
    return p, {k: True for k in p}


def _default_offsets() -> dict:
    p, ok = _model_points()
    Rc, cc = _combo_frame(p, ok, "ears", "top")
    offs = {}
    for cb in HEAD_COMBOS:
        R, c = _combo_frame(p, ok, *cb)
        offs[cb] = (R.T @ Rc, R.T @ (cc - c))  # R_std = R @ Roff ; c_std = c + R @ coff
    return offs


DEFAULT_HEAD_OFFSETS = _default_offsets()


def head_frame(X: np.ndarray, offsets: dict | None = None) -> dict | None:
    """Head frame from triangulated HALPE_26 points ``X`` (26, 3), NaN = missing.

    Returns ``dict(center, R, src, flipped, raw)`` or None (too few points / implausible).
    ``R``'s columns are the head's forward, left and up directions in the world frame; ``raw``
    holds the raw frames of every usable combination (to learn the offsets)."""
    offsets = offsets or DEFAULT_HEAD_OFFSETS
    p = {k: np.asarray(X[i], float) for k, i in HEAD_IDX.items()}
    ok = {k: bool(np.isfinite(v).all()) for k, v in p.items()}
    raw = {}
    for cb in HEAD_COMBOS:
        fr = _combo_frame(p, ok, *cb)
        if fr is not None:
            raw[cb] = fr
    if not raw:
        return None
    cb = next(c for c in HEAD_COMBOS if c in raw)
    Rr, cr = raw[cb]
    Roff, coff = offsets[cb]

    def to_std(Rr_):
        return Rr_ @ Roff, cr + Rr_ @ coff

    R, c = to_std(Rr)
    flipped = False
    if ok["nose"] and float((p["nose"] - c) @ R[:, 0]) < 0:
        # forward points away from the nose: left/right labels are probably swapped (subject
        # seen from behind, or a detection error): try with the sides flipped
        R2, c2 = to_std(Rr @ _FLIP_LR)
        if float((p["nose"] - c2) @ R2[:, 0]) > 0:
            R, c, flipped = R2, c2, True
            raw = {k: (v[0] @ _FLIP_LR, v[1]) for k, v in raw.items()}
        else:
            return None
    return dict(center=c, R=R, src="+".join(cb), flipped=flipped, raw=raw)


def world_head_ref(up, cam_forward) -> np.ndarray:
    """Reference pose "facing the camera, head upright": forward = towards the camera (minus its
    optical axis) projected on the horizontal plane, up = ``up``."""
    u = _unit(np.asarray(up, float))
    f = -np.asarray(cam_forward, float)
    f = _unit(f - u * (f @ u))
    if f is None:  # camera looking straight down / up
        f = _unit(np.cross(u, [1.0, 0, 0])) if abs(u[0]) < 0.9 else _unit(np.cross(u, [0, 1.0, 0]))
    return np.column_stack([f, np.cross(u, f), u])


def euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    """``R = Rz(yaw) Ry(p) Rx(roll)`` -> (yaw, pitch, roll) in degrees, pitch = -p (head up +)."""
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    p = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    return float(yaw), float(-p), float(roll)


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def quat_to_rot(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def invalid_head() -> dict:
    return dict(valid=False, center=np.full(3, np.nan), R=None, R_rel=None,
                quat=np.full(4, np.nan), ypr=(np.nan, np.nan, np.nan), src="", flipped=False)


class HeadPoseTracker:
    """Per frame: triangulated points -> head frame -> smoothing (quaternion and centre,
    One-Euro) -> yaw / pitch / roll relative to the reference.

    Invalid frames (points missing, implausible geometry, a single-frame jump of more than
    ``max_jump_deg``) give ``valid=False`` and do not move the filters."""

    def __init__(self, ref_R: np.ndarray, min_cutoff: float = 1.0, beta: float = 0.5,
                 max_jump_deg: float = 45.0):
        self.world_ref = np.asarray(ref_R, float)
        self.ref = self.world_ref
        self.zeroed = False
        self.f_q = OneEuroFilter(min_cutoff, beta)
        self.f_c = OneEuroFilter(min_cutoff, beta)
        self.q_prev = None
        self.R_last = None
        self.t_last = None
        self.max_jump = float(max_jump_deg)
        self.n_reject = 0
        self.last = invalid_head()
        self.offsets = dict(DEFAULT_HEAD_OFFSETS)
        self.n_learn = {cb: 0 for cb in HEAD_COMBOS}

    def _learn_offsets(self, raw: dict) -> None:
        """While the standard and a fallback combination are both usable, learn this person's
        fallback offset (running mean for the first frames, then a slow EMA)."""
        std = ("ears", "top")
        if std not in raw:
            return
        Rs, cs = raw[std]
        for cb, (Rr, cr) in raw.items():
            if cb == std:
                continue
            Ro, co = Rr.T @ Rs, Rr.T @ (cs - cr)
            n = self.n_learn[cb] = self.n_learn[cb] + 1
            a = max(1.0 / n, 0.02)
            q0, q1 = rot_to_quat(self.offsets[cb][0]), rot_to_quat(Ro)
            if q0 @ q1 < 0:
                q1 = -q1
            q = (1 - a) * q0 + a * q1
            self.offsets[cb] = (quat_to_rot(q / np.linalg.norm(q)),
                                (1 - a) * self.offsets[cb][1] + a * co)

    def zero(self) -> bool:
        """Make the current (smoothed) head pose the 0 deg reference. False without a head."""
        last = self.last
        if last and last["valid"]:
            self.ref = last["R"]
            self.zeroed = True
            return True
        return False

    def reset_zero(self) -> None:
        """Back to "facing camera 1, head upright"."""
        self.ref, self.zeroed = self.world_ref, False

    def update(self, X: np.ndarray | None, t: float) -> dict:
        out = invalid_head()
        hf = head_frame(X, self.offsets) if X is not None else None
        if hf is not None and self.R_last is not None and t - self.t_last < 0.3:
            # a single-frame jump is most likely a left/right or keypoint error: reject it; after
            # a few in a row it is real motion
            if rot_angle_deg(self.R_last, hf["R"]) > self.max_jump and self.n_reject < 5:
                self.n_reject += 1
                hf = None
        if hf is None:
            self.f_q(np.full(4, np.nan), t)
            self.f_c(np.full(3, np.nan), t)
            self.last = out
            return out
        self.n_reject = 0
        self._learn_offsets(hf["raw"])
        q = rot_to_quat(hf["R"])
        if self.q_prev is not None and float(q @ self.q_prev) < 0:  # q and -q: keep continuity
            q = -q
        qs = np.asarray(self.f_q(q, t), float)
        cs = np.asarray(self.f_c(hf["center"], t), float)
        if not np.isfinite(qs).all():
            qs = q
        if not np.isfinite(cs).all():
            cs = np.asarray(hf["center"], float)
        qs = qs / np.linalg.norm(qs)
        self.q_prev = qs
        Rs = quat_to_rot(qs)
        self.R_last, self.t_last = hf["R"], t
        R_rel = self.ref.T @ Rs
        out.update(valid=True, center=cs, R=Rs, R_rel=R_rel, quat=qs, ypr=euler_zyx(R_rel),
                   src=hf["src"], flipped=hf["flipped"])
        self.last = out
        return out


def head_csv_row(frame: int, time_s: float, head: dict | None, zeroed: bool) -> list:
    """One row of ``head_pose.csv`` (:data:`HEAD_CSV_HEADER`); empty cells when invalid."""
    def r(v, k=5):
        return "" if v is None or not np.isfinite(v) else round(float(v), k)

    valid = bool(head and head.get("valid"))
    if valid:
        c, q, ypr, Rm = head["center"], head["quat"], head["ypr"], np.asarray(head["R"]).ravel()
    else:
        c, q, ypr, Rm = [np.nan] * 3, [np.nan] * 4, [np.nan] * 3, [np.nan] * 9
    return ([frame, round(float(time_s), 4), int(valid), "zeroed" if zeroed else "cam1"]
            + [r(v) for v in c] + [r(v, 2) for v in ypr] + [r(v, 6) for v in q]
            + [r(v, 6) for v in Rm])


def project_head_axes(head: dict, cam, frame_size: tuple[int, int],
                      length: float = 0.12) -> np.ndarray | None:
    """Head centre and the tips of its forward / left / up axes (``length`` m) in the pixels of
    a live frame of ``frame_size`` (w, h) of ``cam`` (``calib.LiveCamera``): (4, 2), or None
    when invalid or behind the camera."""
    if not head or not head.get("valid") or head.get("R") is None:
        return None
    c = np.asarray(head["center"], float)
    pts = np.vstack([c] + [c + head["R"][:, k] * length for k in range(3)])
    Xc = (np.asarray(cam.R, float) @ pts.T).T + np.asarray(cam.T, float).reshape(1, 3)
    if (Xc[:, 2] <= 0.05).any():
        return None
    px = cam.project(pts, frame_size)
    if not np.isfinite(px).all() or np.abs(px).max() > 1e5:
        return None
    return px


class HeadCsvWriter:
    """Appends :func:`head_csv_row` rows to ``path`` (opened on the first row)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = None
        self._w = None
        self.rows = 0

    def write(self, frame: int, time_s: float, head: dict | None, zeroed: bool) -> None:
        if self._w is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "w", newline="", encoding="utf-8")
            self._w = csv.writer(self._f)
            self._w.writerow(HEAD_CSV_HEADER)
        self._w.writerow(head_csv_row(frame, time_s, head, zeroed))
        self.rows += 1

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
        self._f = self._w = None
