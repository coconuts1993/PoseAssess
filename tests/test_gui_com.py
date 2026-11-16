"""GUI: the centre of mass from any .trc, without the Wii.

* 6. Results: "Export all angles (CSV)…" also writes <base>_com.csv for the .trc of the loaded
  .mot; the "COM from .trc…" button (also without a project), errors in a message box.
* 5. 3D View: without a fused Wii trial the viewer shows the COM of the shown .trc (toggle
  "COM" + read-out line, drawn at ``viewer._tf(zup_to_yup(com_world))``, plumb line only onto a
  board); with a fused trial nothing changes; COM errors never break the view.
"""

import logging
import os

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from tests.qtutil import pump
from tests.test_gui_results_throwing import _csv, _page as _results_page, _write_mot
from tests.test_gui_results_throwing import _write_trc as _write_throwing_trc

pytestmark = pytest.mark.filterwarnings("ignore:.*AA_UseHighDpiPixmaps.*:DeprecationWarning")

WORLD = ["com_x_world", "com_y_world", "com_z_world"]


@pytest.fixture
def boxes(monkeypatch):
    """Record information / warning / critical boxes instead of showing them."""
    shown = []

    def box(kind):
        def f(parent, title, text, *a, **k):
            shown.append((kind, title, text))
            return QMessageBox.StandardButton.Ok
        return f

    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind, box(kind))
    return shown


@pytest.fixture
def dialogs(monkeypatch):
    """``dialogs["save"]`` / ``dialogs["open"]``: the paths the file dialogs return ("" =
    cancelled); ``dialogs["calls"]``: (kind, start directory) of each call."""
    d = {"save": "", "open": "", "calls": []}

    def save(parent, caption, start="", *a, **k):
        d["calls"].append(("save", start))
        return d["save"], "CSV (*.csv)"

    def open_(parent, caption, start="", *a, **k):
        d["calls"].append(("open", start))
        return d["open"], ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", open_)
    return d


def _write_standing_trc(path, n=12, rate=30.0):
    """HALPE_26 standing pose swaying sideways (Y-up .trc); every COM segment is present."""
    from tests.synth import HALPE26_TRC_MARKERS, STANDING, write_trc

    names = list(HALPE26_TRC_MARKERS)
    base = np.array([STANDING[k] for k in names], float)
    world = np.repeat(base[None], n, axis=0)
    world[:, :, 0] += 0.05 * np.sin(np.linspace(0, np.pi, n))[:, None] * base[None, :, 2]
    world += [0.4, -0.3, 0.0]
    return write_trc(path, names, world[..., [1, 2, 0]], rate)


def _disp(v, p_world):
    from poseassess.core.balance.trc import zup_to_yup

    return v._tf(zup_to_yup(np.asarray(p_world, float).reshape(-1, 3)))


def _com(path):
    from poseassess.core.assessment.com_export import com_trajectory

    return com_trajectory(path)


# ================================================================== 6. Results
def test_com_button_layout(qapp):
    page = _results_page()
    assert page.com_btn.text() == "COM from .trc…" and page.com_btn.isEnabled()
    tip = page.com_btn.toolTip()
    assert "Wii" in tip and "com_x/y/z_world" in tip and "mass_fraction" in tip
    row = page._export_opts
    assert row.indexOf(page.throwing_btn) < row.indexOf(page.com_btn)
    page.show()
    assert row.minimumSize().width() < page._top_bar.minimumSize().width()
    page.close()


def test_export_all_writes_com_csv_for_the_matching_trc(qapp, project, tmp_path, boxes,
                                                        dialogs):
    trc = _write_standing_trc(project.pose3d_dir / "pitch_filt_butterworth.trc")
    page = _results_page(project)
    page._load(_write_mot(project.kinematics_dir / "pitch_filt_butterworth.mot"))
    dialogs["save"] = str(tmp_path / "out" / "pitch")
    page.export_csv_btn.click()
    out = tmp_path / "out" / "pitch_com.csv"
    cols, units = _csv(out)
    assert units == ["s", "m", "m", "m", "m", "m", "m", "-"]
    com = _com(trc)
    np.testing.assert_allclose([float(v) for v in cols["com_x_world"]], com["com_x_world"],
                               atol=1e-5)
    assert set(cols["mass_fraction"]) == {"1.00000"}
    kind, _title, text = boxes[-1]
    assert kind == "information"
    assert "pitch_com.csv (centre of mass from pitch_filt_butterworth.trc)" in text
    assert "pitch_throwing.csv" in text and "pitch_angles.csv" in text


def test_export_all_reports_a_com_failure(qapp, project, tmp_path, boxes, dialogs):
    """Shoulders, hips and arms only (the throwing keypoints) are under 60% of the body mass:
    the COM is not written, everything else is."""
    _write_throwing_trc(project.pose3d_dir / "arms.trc")
    page = _results_page(project)
    page._load(_write_mot(project.kinematics_dir / "arms.mot"))
    dialogs["save"] = str(tmp_path / "arms.csv")
    page.export_csv_btn.click()
    assert (tmp_path / "arms_angles.csv").is_file() and (tmp_path / "arms_throwing.csv").is_file()
    assert not (tmp_path / "arms_com.csv").exists()
    kind, _title, text = boxes[-1]
    assert kind == "information" and "Centre of mass not written (arms.trc)" in text
    assert "60%" in text


def test_com_button_without_project(qapp, tmp_path, boxes, dialogs):
    trc = _write_standing_trc(tmp_path / "anywhere" / "jump.trc")
    page = _results_page()
    dialogs["open"] = str(trc)
    dialogs["save"] = str(tmp_path / "results" / "jump_centre")  # no suffix: .csv added
    page.com_btn.click()
    out = tmp_path / "results" / "jump_centre.csv"
    cols, units = _csv(out)
    assert units[0] == "s" and len(cols["time"]) == 12
    np.testing.assert_allclose([float(v) for v in cols["com_y"]], _com(trc)["com_y"], atol=1e-5)
    assert dialogs["calls"][0] == ("open", "")
    assert dialogs["calls"][1][1] == str(trc.parent / "jump_com.csv")
    kind, _title, text = boxes[-1]
    assert kind == "information" and "jump_centre.csv" in text and "12 frames" in text
    assert "centre of mass in 12" in text and "Y up" in text and "Z up" in text


def test_com_button_starts_in_pose3d_and_reports_errors(qapp, project, tmp_path, boxes,
                                                        dialogs):
    trc = _write_throwing_trc(project.pose3d_dir / "bad.trc", drop=("LShoulder",))
    page = _results_page(project)
    dialogs["open"] = str(trc)
    dialogs["save"] = str(tmp_path / "bad_com.csv")
    page.com_btn.click()
    assert dialogs["calls"][0] == ("open", str(project.pose3d_dir))
    assert dialogs["calls"][1][1] == str(project.root / "bad_com.csv")
    kind, title, text = boxes[-1]
    assert kind == "critical" and "left shoulder" in text
    assert not (tmp_path / "bad_com.csv").exists()
    n = len(boxes)
    dialogs["open"] = ""
    page.com_btn.click()
    dialogs["open"], dialogs["save"] = str(trc), ""
    page.com_btn.click()
    assert len(boxes) == n  # cancelled dialogs: nothing happens


# ================================================================== 3D View: viewer
def _viewer(trc):
    from poseassess.gui.widgets.balance_3d import BalanceSkeleton3DViewer

    v = BalanceSkeleton3DViewer()
    assert v.load_trc(trc)
    return v


def _set_com(v, trc):
    com = _com(trc)
    v.set_trc_com(com.index.to_numpy(), com[WORLD].to_numpy(), com["mass_fraction"].to_numpy())
    return com


def test_viewer_draws_the_trc_com(qapp, tmp_path):
    trc = _write_standing_trc(tmp_path / "s.trc")
    v = _viewer(trc)
    com = _set_com(v, trc)
    it = v._bal_items
    assert v.has_trc_com() and not v.has_balance()
    # only the COM toggle (checked by default, like in the Wii mode) and the read-out
    assert v.com_check.isVisibleTo(v) and v.com_check.isChecked()
    assert [c for c in v._toggles if c.isVisibleTo(v)] == [v.com_check]
    assert v.balance_info.isVisibleTo(v)
    assert "no plumb line" in v.com_check.toolTip().lower()
    assert "com_x/y/z_world" in v.balance_info.toolTip()
    world = com[WORLD].to_numpy()
    for frame in (0, 5, 11):
        v._show_frame(frame)
        np.testing.assert_allclose(it["com"].pos.reshape(-1, 3)[0], _disp(v, world[frame])[0],
                                   atol=1e-9)
        assert it["com"].visible()
        assert not it["plumb"].visible() and not it["plumb_foot"].visible()
        assert not it["cop"].visible() and not it["outline"].visible()
        x, y, z = world[frame]
        text = v.balance_info.text()
        assert f"X {x:+.3f} / Y {y:+.3f} / Z {z:+.3f} m" in text
        assert "keypoints of the .trc" in text and "Wii" not in text
    # the COM is drawn in the skeleton's frame: near the displayed pelvis
    hips = (v._pt("RHip") + v._pt("LHip")) / 2
    assert np.linalg.norm(it["com"].pos.reshape(-1, 3)[0] - hips) < 0.2
    v.com_check.setChecked(False)
    assert not it["com"].visible()
    v.com_check.setChecked(True)
    assert it["com"].visible()
    v.set_trc_com(None)
    assert not v.has_trc_com() and not it["com"].visible()
    assert not v.com_check.isVisibleTo(v) and not v.balance_info.isVisibleTo(v)


def test_viewer_trc_com_frames_without_com_and_new_trc(qapp, tmp_path):
    trc = _write_standing_trc(tmp_path / "s.trc")
    v = _viewer(trc)
    com = _com(trc)
    world = com[WORLD].to_numpy().copy()
    world[3] = np.nan
    frac = com["mass_fraction"].to_numpy().copy()
    frac[4] = 0.8
    v.set_trc_com(com.index.to_numpy(), world, frac)
    v._show_frame(3)
    assert not v._bal_items["com"].visible() and "none for this frame" in v.balance_info.text()
    v._show_frame(4)
    assert "80 % of the body mass" in v.balance_info.text()
    with pytest.raises(ValueError):
        v.set_trc_com(com.index.to_numpy(), world[:5], frac)
    assert v.has_trc_com()  # unchanged
    v.set_trc_com(com.index.to_numpy(), np.full_like(world, np.nan), frac)
    assert not v.has_trc_com() and not v.com_check.isVisibleTo(v)
    _set_com(v, trc)
    assert v.load_trc(_write_standing_trc(tmp_path / "other.trc", n=8))
    assert not v.has_trc_com() and not v._bal_items["com"].visible()  # it was the old .trc's


def test_viewer_trc_com_with_a_board_has_the_plumb_line(qapp, demo_trial):
    from poseassess.core.balance.board import load_board
    from poseassess.core.balance.fusion import plumb_point

    board = load_board(demo_trial["project"])
    v = _viewer(demo_trial["trc"])
    v.set_balance(None, board)  # board only (no recording)
    com = _set_com(v, demo_trial["trc"])
    assert "board surface" in v.com_check.toolTip()
    world = com[WORLD].to_numpy()
    v._show_frame(40)
    it = v._bal_items
    c = _disp(v, world[40])[0]
    foot = _disp(v, plumb_point(board, world[40]))[0]
    np.testing.assert_allclose(it["plumb"].pos, np.vstack([c, foot]), atol=1e-9)
    assert it["plumb"].visible() and it["plumb_foot"].visible() and it["outline"].visible()
    assert v.board_check.isVisibleTo(v) and v.com_check.isVisibleTo(v)


def test_viewer_a_fused_trial_wins(qapp, demo_trial):
    from poseassess.core.balance.board import load_board
    from poseassess.gui.widgets.balance_3d import COM_TIP_WII, INFO_TIP_WII
    from tests.synth import fused_from_demo

    fused = fused_from_demo(demo_trial)
    v = _viewer(demo_trial["trc"])
    _set_com(v, demo_trial["trc"])
    v.set_balance(fused, load_board(demo_trial["project"]))
    assert not v.has_trc_com() and v.has_balance()
    assert v.com_check.toolTip() == COM_TIP_WII and v.balance_info.toolTip() == INFO_TIP_WII
    _set_com(v, demo_trial["trc"])  # ignored while fused data is shown
    assert not v.has_trc_com()
    v._show_frame(30)
    assert "Wii t" in v.balance_info.text()


# ================================================================== 3D View: page
def _viz_page(state):
    from poseassess.gui.pages.viz3d_page import Viz3DPage

    page = Viz3DPage(state)
    page.resize(1000, 700)
    page.show()
    return page


def test_page_without_wii_shows_the_trc_com(qapp, project):
    from poseassess.gui.state import AppState

    trc = _write_standing_trc(project.pose3d_dir / "pitch_filt.trc")
    state = AppState()
    page = _viz_page(state)
    state.open_project(project.root)
    pump(0.05)
    v = page.viewer
    assert v.has_trc_com() and not v.has_balance()
    assert v.com_check.isVisible() and v.com_check.isChecked()
    assert v.balance_info.isVisible() and not page.wii_status.isVisible()
    world = _com(trc)[WORLD].to_numpy()
    v._show_frame(7)
    np.testing.assert_allclose(v._bal_items["com"].pos.reshape(-1, 3)[0],
                               _disp(v, world[7])[0], atol=1e-9)
    assert f"Z {world[7, 2]:+.3f} m" in v.balance_info.text()
    assert not v._bal_items["plumb"].visible()
    page.close()


def test_page_trc_com_without_project_and_errors(qapp, tmp_path, monkeypatch, caplog):
    from poseassess.core.assessment import com_export
    from poseassess.gui.state import AppState

    trc = _write_standing_trc(tmp_path / "saved" / "s.trc")
    state = AppState()
    page = _viz_page(state)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(trc), ""))
    page._browse()  # no project open
    assert page.viewer._trc is not None and page.viewer.has_trc_com()
    # a .trc without a COM (no trunk): the COM stays hidden, the skeleton plays
    bad = _write_throwing_trc(tmp_path / "saved" / "arms.trc", drop=("RHip",))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), ""))
    page._browse()
    assert page.viewer._trc is not None and not page.viewer.has_trc_com()
    assert not page.viewer.com_check.isVisible()

    def boom(path):
        raise RuntimeError("COM exploded")

    monkeypatch.setattr(com_export, "com_trajectory", boom)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(trc), ""))
    with caplog.at_level(logging.ERROR, logger="poseassess.gui.pages.viz3d_page"):
        page._browse()  # never raises into Qt
    assert "COM exploded" in caplog.text
    assert page.viewer._trc is not None and not page.viewer.has_trc_com()
    page.viewer._show_frame(3)
    page.close()


def test_page_does_not_compute_the_com_of_a_changed_trc(qapp, project):
    from poseassess.gui.state import AppState

    trc = _write_standing_trc(project.pose3d_dir / "s_filt.trc")
    state = AppState()
    page = _viz_page(state)
    state.open_project(project.root)
    pump(0.05)
    assert page.viewer.has_trc_com()
    trc.write_text(trc.read_text())  # the pipeline wrote the .trc again
    t = trc.stat().st_mtime + 5
    os.utime(trc, (t, t))
    state.notify_balance_changed("trial")
    assert not page.viewer.has_trc_com()
    assert "changed on disk" in page.wii_status.text() and "Reload" in page.wii_status.text()
    assert "Wii" not in page.wii_status.text()
    page._refresh_list()  # "Reload"
    pump(0.05)
    assert page.viewer.has_trc_com() and not page.wii_status.isVisible()
    page.close()


def test_page_with_wii_is_unchanged_and_falls_back_to_the_trc_com(qapp, demo_trial,
                                                                   monkeypatch):
    from poseassess.core.balance import fusion
    from poseassess.core.balance.trial import Alignment, load_trial, save_trial, set_recording
    from poseassess.gui.state import AppState

    proj = demo_trial["project"]
    state = AppState()
    page = _viz_page(state)
    state.open_project(proj.root)
    pump(0.05)
    v = page.viewer
    # a fused Wii trial: its COM (fused.com_world, the same values), no .trc COM
    assert v._fused is not None and not v.has_trc_com() and v.com_check.isVisible()
    np.testing.assert_array_equal(v._fused.com_world, _com(demo_trial["trc"])[WORLD].to_numpy())
    # alignment "none" still fuses (COM without force data): unchanged
    trial = load_trial(proj)
    trial.alignment = Alignment("none")
    save_trial(proj, trial)
    state.notify_balance_changed("alignment")
    assert v._fused is not None and not v.has_trc_com()
    assert "not aligned" in v.balance_info.text()
    # the fusion fails: the board and the .trc COM with its plumb line onto the board
    monkeypatch.setattr(fusion, "fuse_trial",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("broken recording")))
    state.notify_balance_changed("trial")
    assert v._fused is None and v._board is not None and v.has_trc_com()
    assert "broken recording" in page.wii_status.text()
    v._show_frame(20)
    assert v._bal_items["com"].visible() and v._bal_items["plumb"].visible()
    assert "keypoints of the .trc" in v.balance_info.text()
    monkeypatch.undo()
    # no recording any more (board only): the .trc COM as well
    set_recording(proj, None)
    state.notify_balance_changed("trial")
    assert v._fused is None and v.has_trc_com() and "board only" in page.wii_status.text()
    page.close()


def test_page_draws_the_com_of_a_mm_trc_with_its_skeleton(qapp, tmp_path):
    """A .trc in mm (Units header): the viewer draws the skeleton in the file's units, the COM
    is computed in metres; the point must still sit on the skeleton, the read-out in metres."""
    from poseassess.gui.state import AppState

    m_trc = _write_standing_trc(tmp_path / "m" / "s.trc")
    lines = m_trc.read_text().splitlines()
    head = lines[:5]
    head[2] = head[2].replace("\tm\t", "\tmm\t")
    rows = []
    for ln in lines[5:]:
        parts = ln.split("\t")
        rows.append("\t".join(parts[:2] + [f"{float(p) * 1000:.3f}" if p else "" for p in parts[2:]]))
    mm_trc = tmp_path / "mm" / "s.trc"
    mm_trc.parent.mkdir()
    mm_trc.write_text("\n".join(head + rows) + "\n")
    world_m = _com(m_trc)[WORLD].to_numpy()
    np.testing.assert_allclose(_com(mm_trc)[WORLD].to_numpy(), world_m, atol=1e-6)

    page = _viz_page(AppState())                   # no project: "Load .trc..." path
    assert page.viewer.load_trc(str(mm_trc))
    page._set_balance_source(str(mm_trc))
    pump(0.05)
    v = page.viewer
    assert v.has_trc_com()
    v._show_frame(4)
    drawn = v._bal_items["com"].pos.reshape(-1, 3)[0]
    np.testing.assert_allclose(drawn, _disp(v, world_m[4] * 1000.0)[0], atol=1e-6)
    hips = (v._pt("RHip") + v._pt("LHip")) / 2       # the skeleton in mm display units
    assert np.linalg.norm(drawn - hips) < 200.0
    x, y, z = world_m[4]
    assert f"X {x:+.3f} / Y {y:+.3f} / Z {z:+.3f} m" in v.balance_info.text()
    assert not v._bal_items["plumb"].visible()
    with pytest.raises(ValueError):
        v.set_trc_com(np.zeros(2), np.zeros((2, 3)), None, display_scale=0.0)
    page.close()
