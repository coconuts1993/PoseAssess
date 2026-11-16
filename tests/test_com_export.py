"""CORE: ``core.assessment.com_export`` - whole-body COM of any .trc without the Wii: a hand
computation with Winter's fractions, translation / rotation invariance, .trc axes vs world axes
(``yup_to_zup``), NaN / incomplete frames with ``mass_fraction``, identical to
``fuse_trial``'s ``com_world``, Units mm, CSV layout and errors."""

import csv

import numpy as np
import pytest

from poseassess.core.assessment.com_export import (
    COM_COLUMNS,
    TRC_COLUMNS,
    WORLD_COLUMNS,
    com_trajectory,
    export_com_csv,
    write_com_csv,
)
from poseassess.core.balance.com import center_of_mass
from poseassess.core.balance.trc import read_trc_full, yup_to_zup, zup_to_yup
from tests import synth

NAMES = list(synth.HALPE26_TRC_MARKERS)


def standing_world(n=1) -> np.ndarray:
    """(n, K, 3) HALPE_26 standing pose; the body frame is the world (x right, y front, z up)."""
    return np.repeat(np.array([synth.STANDING[k] for k in NAMES], float)[None], n, axis=0)


def write(path, world, names=NAMES, rate=30.0):
    """Pose2Sim-style .trc (Y-up) of world points (n, K, 3)."""
    return synth.write_trc(path, names, zup_to_yup(world), rate)


def hand_com(p: dict) -> np.ndarray:
    """Winter (2009) Table 4.1 by hand: (mass fraction, segment COM) for HALPE_26 keypoints."""
    p = {k: np.asarray(v, float) for k, v in p.items()}

    def at(a, b, r):
        return a + r * (b - a)

    parts = [(0.081, p["Head"]),  # no ears in HALPE_26: the Head keypoint
             (0.497, at((p["LShoulder"] + p["RShoulder"]) / 2, (p["LHip"] + p["RHip"]) / 2, .5))]
    for s in "RL":
        parts += [(0.028, at(p[f"{s}Shoulder"], p[f"{s}Elbow"], 0.436)),
                  (0.022, at(p[f"{s}Elbow"], p[f"{s}Wrist"], 0.682)),
                  (0.100, at(p[f"{s}Hip"], p[f"{s}Knee"], 0.433)),
                  (0.0465, at(p[f"{s}Knee"], p[f"{s}Ankle"], 0.433)),
                  (0.0145, at(p[f"{s}Heel"], p[f"{s}BigToe"], 0.5))]
    m = np.array([w for w, _ in parts])
    assert m.sum() == pytest.approx(1.0)
    return (m[:, None] * np.array([c for _, c in parts])).sum(axis=0) / m.sum()


def _csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


# ------------------------------------------------------------------ method
def test_standing_pose_equals_the_hand_computation(tmp_path):
    trc = write(tmp_path / "stand.trc", standing_world(3))
    com = com_trajectory(trc)
    assert list(com.columns) == list(COM_COLUMNS) and com.index.name == "time"
    np.testing.assert_allclose(com.index, [0, 1 / 30, 2 / 30], atol=1e-6)
    expect = hand_com(synth.STANDING)
    np.testing.assert_allclose(com[list(WORLD_COLUMNS)].to_numpy(), [expect] * 3, atol=1e-6)
    assert expect[0] == pytest.approx(0.0, abs=1e-12)  # left-right symmetric pose
    assert 0.9 < expect[2] < 1.1                         # about hip height
    np.testing.assert_allclose(com["mass_fraction"], 1.0)
    # the .trc axes: Pose2Sim Y-up, (X', Y', Z') = (world Y, world Z, world X)
    np.testing.assert_allclose(com[list(TRC_COLUMNS)].to_numpy(), [expect[[1, 2, 0]]] * 3,
                               atol=1e-6)


def test_translation_and_rotation_invariance(tmp_path):
    w = standing_world(2)
    base = com_trajectory(write(tmp_path / "a.trc", w))[list(WORLD_COLUMNS)].to_numpy()
    a = np.deg2rad(35.0)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    t = np.array([1.5, -2.0, 0.25])
    moved = com_trajectory(write(tmp_path / "b.trc", w @ R.T + t))[list(WORLD_COLUMNS)]
    np.testing.assert_allclose(moved.to_numpy(), base @ R.T + t, atol=1e-6)


def test_trc_axes_and_world_axes(tmp_path):
    """com_x/y/z = the COM of the file's own (Y-up) coordinates; the world columns are
    ``yup_to_zup`` of them, as the 3D View / fused table use."""
    rng = np.random.default_rng(3)
    w = standing_world(4) + rng.normal(0, 0.02, (4, len(NAMES), 3))
    p = write(tmp_path / "noisy.trc", w)
    com = com_trajectory(p)
    trc_cols = com[list(TRC_COLUMNS)].to_numpy()
    world_cols = com[list(WORLD_COLUMNS)].to_numpy()
    np.testing.assert_array_equal(yup_to_zup(trc_cols), world_cols)
    np.testing.assert_array_equal(zup_to_yup(world_cols), trc_cols)
    raw = read_trc_full(p)
    for i in range(4):
        np.testing.assert_allclose(trc_cols[i], center_of_mass(raw.coords[i], raw.names),
                                   atol=1e-12)
        np.testing.assert_allclose(world_cols[i], hand_com(dict(zip(NAMES, w[i]))), atol=1e-5)


def test_incomplete_frames_mass_fraction_and_nan(tmp_path):
    w = standing_world(6)
    ix = {n: i for i, n in enumerate(NAMES)}
    w[1, ix["LWrist"]] = np.nan                                  # - left forearm + hand
    w[2, [ix["RKnee"], ix["LKnee"]]] = np.nan                    # - thighs and shanks
    w[3, ix["RShoulder"]] = np.nan                               # no trunk: no COM
    keep = [ix[n] for n in ("RShoulder", "LShoulder", "RHip", "LHip", "Head")]
    w[4, [i for i in range(len(NAMES)) if i not in keep]] = np.nan  # trunk + head: 57.8 %
    w[5] = np.nan                                                # nothing
    com = com_trajectory(write(tmp_path / "gaps.trc", w))
    frac = com["mass_fraction"].to_numpy()
    np.testing.assert_allclose(frac[:3], [1.0, 1.0 - 0.022, 1.0 - 0.2 - 0.093], atol=1e-12)
    assert np.isnan(frac[3:]).all()
    vals = com.to_numpy()
    assert np.isfinite(vals[:3]).all() and np.isnan(vals[3:]).all()
    # the renormalised COM without the left forearm + hand, by hand
    p = dict(zip(NAMES, w[1]))
    full = hand_com(dict(zip(NAMES, w[0])))
    lf = p["LElbow"] + 0.682 * (synth.STANDING["LWrist"] - p["LElbow"])
    expect = (full - 0.022 * lf) / (1 - 0.022)
    np.testing.assert_allclose(com[list(WORLD_COLUMNS)].to_numpy()[1], expect, atol=1e-6)


def test_equals_the_wii_fusion_com(demo_trial):
    """Same file, same reader, same model: identical to ``fuse_trial``'s com_world, also with
    incomplete frames."""
    from poseassess.core.balance.fusion import fuse_trial

    trc = read_trc_full(demo_trial["trc"])
    coords = trc.coords.copy()
    coords[5, trc.names.index("RShoulder")] = np.nan   # no COM
    coords[6, trc.names.index("LKnee")] = np.nan       # COM without the left leg
    synth.write_trc(demo_trial["trc"], trc.names, coords, trc.data_rate)
    fused = fuse_trial(demo_trial["project"], trc_path=demo_trial["trc"])
    com = com_trajectory(demo_trial["trc"])
    np.testing.assert_array_equal(com[list(WORLD_COLUMNS)].to_numpy(), fused.com_world)
    np.testing.assert_array_equal(com.index.to_numpy(), fused.trc_time)
    assert np.isnan(fused.com_world[5]).all() and np.isfinite(fused.com_world[6]).all()
    assert com["mass_fraction"].iloc[6] == pytest.approx(1 - 0.1 - 0.0465)


def test_units_mm_are_scaled_to_metres(tmp_path):
    w = standing_world(2)
    m = com_trajectory(write(tmp_path / "m.trc", w))
    p = synth.write_trc(tmp_path / "mm.trc", NAMES, zup_to_yup(w) * 1000.0, 30.0)
    lines = p.read_text().splitlines()
    lines[2] = lines[2].replace("\tm\t", "\tmm\t")
    p.write_text("\n".join(lines) + "\n")
    np.testing.assert_allclose(com_trajectory(p).to_numpy(), m.to_numpy(), atol=1e-6)


def test_errors_name_the_reason(tmp_path):
    w = standing_world(2)
    names = [n for n in NAMES if n not in ("LShoulder", "RHip")]
    sub = w[:, [NAMES.index(n) for n in names]]
    with pytest.raises(ValueError, match="left shoulder, right hip"):
        com_trajectory(write(tmp_path / "noshoulder.trc", sub, names))
    trunk = ["RShoulder", "LShoulder", "RHip", "LHip"]
    with pytest.raises(ValueError, match="60%"):
        com_trajectory(write(tmp_path / "trunk.trc", w[:, [NAMES.index(n) for n in trunk]],
                             trunk))
    bad = tmp_path / "bad.trc"
    bad.write_text("not a trc\n")
    with pytest.raises(ValueError, match="not a TRC"):
        com_trajectory(bad)


# ------------------------------------------------------------------ CSV
def test_csv_layout(tmp_path):
    w = standing_world(3)
    w[1, NAMES.index("RHip")] = np.nan  # no COM in the second row
    trc = write(tmp_path / "s.trc", w)
    out = export_com_csv(trc, tmp_path / "new" / "dir" / "s_com.csv")
    assert out == tmp_path / "new" / "dir" / "s_com.csv"
    rows = _csv(out)
    assert rows[0] == ["time", "com_x", "com_y", "com_z", "com_x_world", "com_y_world",
                       "com_z_world", "mass_fraction"]
    assert rows[1] == ["s", "m", "m", "m", "m", "m", "m", "-"]
    assert len(rows) == 2 + 3
    assert rows[2][0] == "0.00000" and rows[3][0] == "0.03333"
    assert rows[3][1:] == [""] * 7  # NaN -> empty cells
    expect = hand_com(synth.STANDING)
    assert rows[2][1:] == [f"{v:.5f}" for v in (*expect[[1, 2, 0]], *expect, 1.0)]
    assert rows[4][1:] == rows[2][1:]
    # write_com_csv gives the same file from a DataFrame
    again = write_com_csv(com_trajectory(trc), tmp_path / "again.csv")
    assert _csv(again) == rows


def test_package_exports():
    from poseassess.core import assessment

    for name in ("com_trajectory", "write_com_csv", "export_com_csv", "COM_COLUMNS"):
        assert name in assessment.__all__ and hasattr(assessment, name)
