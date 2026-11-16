"""Whole-body centre of mass (COM) of any .trc, without the Wii Balance Board.

The Wii fusion (``core.balance.fusion.fuse_trial``) computes the COM only for a trial with a Wii
recording; ``com_trajectory`` gives the same COM for any .trc (a pitch, a jump, a walk), and
``export_com_csv`` writes it as CSV (6. Results: "COM from .trc…" and "Export all angles
(CSV)…"; the 3D View shows it with its "COM" toggle when there is no Wii data).

Method
------
``core.balance.com.center_of_mass`` on every .trc row: the segment model of Winter (2009),
*Biomechanics and Motor Control of Human Movement*, Table 4.1. Each segment has a fixed share of
the body mass and its COM at a fixed fraction of its length from the proximal end:

* head 8.1 % (midpoint of the ears, else the Head / Nose keypoint);
* trunk 49.7 % (mid-shoulders -> mid-hips, 50 %);
* upper arm 2.8 % each (shoulder -> elbow, 43.6 %);
* forearm + hand 2.2 % each (elbow -> wrist, 68.2 %);
* thigh 10.0 % each (hip -> knee, 43.3 %);
* shank 4.65 % each (knee -> ankle, 43.3 %);
* foot 1.45 % each (heel -> toe, 50 %; the ankle stands in for a missing heel).

The COM is the mass-weighted mean of the segment COMs found. Missing segments are left out and
the others renormalised; ``mass_fraction`` is the share of the body mass whose segments were
found (1 = all, at least 0.6). A row is NaN (no COM) without the trunk (both shoulders and both
hips) or when the segments found are less than 60 % of the body mass. Only mass FRACTIONS are
used: the body mass is not needed (and does not change the COM position).

Columns and axes
----------------
* ``com_x, com_y, com_z``: the .trc's own axes, metres (the file's Units are scaled to metres).
  Pose2Sim .trc files are Y-up like OpenSim: these are the axes of OpenSim's ground, the same as
  ``center_of_mass_X/Y/Z`` of an OpenSim BodyKinematics analysis of the model scaled / moved
  with this .trc (``kinematics/<name>.osim`` + ``<name>.mot``), which can be compared with them.
* ``com_x_world, com_y_world, com_z_world``: the calibration world (Calib.toml, origin and axes
  of the extrinsic checkerboard, Z up when it lay on the floor), metres = ``yup_to_zup`` of the
  above (world X = .trc Z, world Y = .trc X, world Z = .trc Y). These are the axes "X / Y / Z" of
  the 3D View and the ``com_*_world`` columns of the Wii fused table: for the same .trc the
  values are identical to ``FusedTrial.com_world``.
* ``mass_fraction``: see above (no unit).

The file is read with ``core.balance.trc.read_trc_full`` (empty fields = missing, Units scaled,
all rows with a numeric Time), exactly like ``fuse_trial``. The index is the .trc Time (s).

Limits
------
* The keypoints are joint centres estimated by 2D pose models and triangulated, not anatomical
  markers; the segment fractions are those of an average adult (Winter): the COM is an estimate
  (a few centimetres), better for its motion than for its absolute position.
* Hands and feet are approximate: the hand is part of the forearm segment ending at the wrist
  (no hand keypoint), the foot runs heel -> big toe. A held object (ball, bat, glove) is not
  part of the model.
* The trunk is needed; without the legs (knees / ankles) the COM is biased upwards (a warning
  is logged once).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from ..balance.com import SEGMENTS, KeypointIndex, center_of_mass
from ..balance.trc import TrcTrajectories, read_trc_full, zup_to_yup

TRC_COLUMNS = ("com_x", "com_y", "com_z")
WORLD_COLUMNS = ("com_x_world", "com_y_world", "com_z_world")
COM_COLUMNS = TRC_COLUMNS + WORLD_COLUMNS + ("mass_fraction",)
COM_UNITS = ("m",) * 6 + ("-",)
_UNIT = dict(zip(COM_COLUMNS, COM_UNITS))
_SEGMENT_MASS = {seg: m for seg, m, *_ in SEGMENTS}
_TRUNK_PARTS = (("l", "shoulder", "left shoulder"), ("r", "shoulder", "right shoulder"),
                ("l", "hip", "left hip"), ("r", "hip", "right hip"))


def _as_trc(trc: TrcTrajectories | str | Path) -> TrcTrajectories:
    return trc if isinstance(trc, TrcTrajectories) else read_trc_full(trc)


def com_world_rows(trc: TrcTrajectories) -> tuple[np.ndarray, np.ndarray]:
    """``(com_world (N,3), mass_fraction (N,))`` of every row of ``trc``: the COM in the
    calibration world (Z up), computed exactly like ``fuse_trial`` (``center_of_mass`` of
    ``trc.world()[i]``); NaN rows where there is no COM."""
    world = trc.world()
    n = trc.n_frames
    com = np.full((n, 3), np.nan)
    frac = np.full(n, np.nan)
    for i in range(n):
        c, segs = center_of_mass(world[i], trc.names, return_segments=True)
        if c is not None:
            com[i] = c
            frac[i] = sum(_SEGMENT_MASS[s] for s in segs)
    return com, frac


def _no_com_reason(trc: TrcTrajectories) -> str:
    idx = KeypointIndex(trc.names)
    missing = [label for side, part, label in _TRUNK_PARTS if idx.find(side, part) is None]
    if missing:
        return (f"the .trc has no {', '.join(missing)} keypoint; the trunk (both shoulders "
                "and both hips) is needed for the centre of mass")
    return ("no frame has the trunk (both shoulders and both hips) plus enough other segments "
            "for 60% of the body mass (e.g. both knees)")


def com_trajectory(trc: TrcTrajectories | str | Path) -> pd.DataFrame:
    """Whole-body COM of a .trc (``TrcTrajectories`` or a path), indexed by the .trc Time (s):
    columns ``COM_COLUMNS`` (com_x/y/z in the .trc axes, com_x/y/z_world in the calibration
    world, mass_fraction; see the module docstring); NaN rows where there is no COM.
    ``ValueError`` when no frame has a COM (the reason is in the message) or the file is not a
    .trc."""
    trc = _as_trc(trc)
    com_w, frac = com_world_rows(trc)
    if not np.isfinite(frac).any():
        raise ValueError(f"{Path(trc.path).name}: no centre of mass: {_no_com_reason(trc)}.")
    data = np.column_stack([zup_to_yup(com_w), com_w, frac])
    index = pd.Index(np.asarray(trc.times, dtype=float), name="time")
    return pd.DataFrame(data, index=index, columns=list(COM_COLUMNS))


def write_com_csv(com: pd.DataFrame, path: str | Path) -> Path:
    """Write ``com_trajectory`` output: header row (time + columns), units row (s, m, m, m, m,
    m, m, -), then one row per frame (%.5f, NaN as an empty cell)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time"] + list(com.columns))
        w.writerow(["s"] + [_UNIT.get(c, "") for c in com.columns])
        for t, row in zip(com.index.to_numpy(dtype=float), com.to_numpy(dtype=float)):
            w.writerow([f"{t:.5f}"] + [f"{x:.5f}" if np.isfinite(x) else "" for x in row])
    return path


def export_com_csv(trc: TrcTrajectories | str | Path, path: str | Path) -> Path:
    """Compute ``com_trajectory`` of ``trc`` (``TrcTrajectories`` or a .trc path) and write it
    to ``path`` (``write_com_csv`` layout); return the path."""
    return write_com_csv(com_trajectory(trc), path)
