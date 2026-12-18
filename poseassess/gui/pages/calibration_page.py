"""Calibration page.

Two tabs:
  • Select frames  — scrub each camera's video and capture calibration frames
                     (intrinsic: many; extrinsic: one reference frame).
  • Corners & run  — click/auto-detect the board corners on the captured
                     extrinsic frame, then run intrinsic+extrinsic calibration
                     to produce Calib.toml.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, QObject, Signal, QRectF
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGraphicsScene,
    QGraphicsView, QGroupBox, QHBoxLayout, QLabel, QListWidget, QMessageBox,
    QPlainTextEdit, QPushButton, QRadioButton, QTabWidget, QVBoxLayout, QWidget,
)


class _ZoomView(QGraphicsView):
    """Read-only image view with wheel-zoom and drag-pan (for calib QC)."""
    def __init__(self):
        super().__init__()
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self._item = None

    def set_bgr(self, img):
        import numpy as np
        h, w = img.shape[:2]
        rgb = img[:, :, ::-1].copy()
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self._scene.clear()
        self._item = self._scene.addPixmap(QPixmap.fromImage(qimg))
        self._scene.setSceneRect(QRectF(0, 0, w, h))
        self.resetTransform()
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

    def clear(self):
        self._scene.clear(); self._item = None

    def wheelEvent(self, ev):
        self.scale(1.25 if ev.angleDelta().y() > 0 else 0.8,
                   1.25 if ev.angleDelta().y() > 0 else 0.8)

from poseassess.core.calibration import save_clicked_points
from ..widgets.frame_selector import FrameSelector
from ..widgets.corner_picker import CornerPicker
from .base_page import BasePage

VIDEO_EXTS = ("*.mp4", "*.MP4", "*.avi", "*.AVI", "*.mov", "*.MOV", "*.mkv")


class _CalibWorker(QObject):
    log = Signal(str)
    done = Signal(bool, str)

    def __init__(self, project):
        super().__init__()
        self.project = project

    def run(self):
        try:
            from ..workers import silence_matplotlib_gui
            silence_matplotlib_gui()
            from poseassess.core.calibration import calibrate_project
            outcome = calibrate_project(self.project, progress=self.log.emit)
            self.done.emit(True, f"Calib.toml written: {outcome.calib_toml}")
        except Exception as e:  # noqa: BLE001
            self.done.emit(False, f"{type(e).__name__}: {e}")


class _AutoCornersWorker(QObject):
    """Detect the extrinsic board on every camera (version 1 pipeline)."""
    log = Signal(str)
    done = Signal(list)

    def __init__(self, project):
        super().__init__()
        self.project = project

    def run(self):
        results = []
        try:
            from poseassess.core.calibration.orchestrator import auto_detect_extrinsic_corners
            for i in range(1, self.project.config.num_cameras + 1):
                self.log.emit(f"[auto] {self.project.cam_name(i)}: detecting…")
                r = auto_detect_extrinsic_corners(self.project, i, save=True)
                self.log.emit(f"[auto] {self.project.cam_name(i)}: {r.message}")
                results.append(r)
        except Exception as e:  # noqa: BLE001
            self.log.emit(f"[auto] failed: {type(e).__name__}: {e}")
        self.done.emit(results)


class _ExtractWorker(QObject):
    log = Signal(str)
    done = Signal(int)

    def __init__(self, video_path, out_dir, corners_nb, max_frames=20, step=15, board=None):
        super().__init__()
        self.board = board
        self.video_path = video_path
        self.out_dir = out_dir
        self.corners_nb = corners_nb
        self.max_frames = max_frames
        self.step = step

    def run(self):
        self.error = None
        try:
            from poseassess.core.calibration import auto_extract_intrinsic_frames
            saved = auto_extract_intrinsic_frames(
                self.video_path, self.out_dir, self.corners_nb,
                max_frames=self.max_frames, step=self.step, progress=self.log.emit,
                board=self.board)
            self.done.emit(len(saved))
        except Exception as e:  # noqa: BLE001
            self.error = str(e) or type(e).__name__
            self.log.emit(f"extract failed: {type(e).__name__}: {e}")
            self.done.emit(0)


class CalibrationPage(BasePage):
    nav_title = "2. Calibration"

    def __init__(self, state):
        super().__init__(state)
        self._thread = None
        self._worker = None

        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        self.tabs.addTab(self._build_frames_tab(), "Select frames")
        self._corners_tab = self._build_corners_tab()
        self.tabs.addTab(self._corners_tab, "Corners & run")
        self._verify_tab = self._build_verify_tab()
        self.tabs.addTab(self._verify_tab, "Verify (cube)")
        # auto-refresh Verify whenever it's opened, so it always reflects the
        # latest Calib.toml + corners (re-running calibration won't leave a stale
        # cube behind).
        self.tabs.currentChanged.connect(self._on_tab_changed)

    # ================= Tab 1: frame selection ============================== #
    def _build_frames_tab(self) -> QWidget:
        w = QWidget()
        root = QHBoxLayout(w)

        left = QWidget(); left.setFixedWidth(230)
        lv = QVBoxLayout(left)

        cam_box = QGroupBox("Camera")
        cb = QVBoxLayout(cam_box)
        self.cam_combo = QComboBox()
        self.cam_combo.currentIndexChanged.connect(self._reload_video)
        cb.addWidget(self.cam_combo)
        lv.addWidget(cam_box)

        mode_box = QGroupBox("Mode")
        mb = QVBoxLayout(mode_box)
        self.rb_intri = QRadioButton("Intrinsic (many frames)")
        self.rb_extri = QRadioButton("Extrinsic (one frame)")
        self.rb_extri.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.rb_intri); grp.addButton(self.rb_extri)
        self.rb_intri.toggled.connect(self._reload_video)
        mb.addWidget(self.rb_intri); mb.addWidget(self.rb_extri)
        lv.addWidget(mode_box)

        browse = QPushButton("Load video manually…")
        browse.clicked.connect(self._browse_video)
        lv.addWidget(browse)

        self.auto_extract_btn = QPushButton("⚙ Auto-extract intrinsic frames")
        self.auto_extract_btn.setToolTip(
            "Scan the current camera's video and save well-spread frames where "
            "the checkerboard is detected (Intrinsic mode).")
        self.auto_extract_btn.clicked.connect(self._auto_extract_intrinsic)
        lv.addWidget(self.auto_extract_btn)

        lv.addWidget(QLabel("Captured frames:"))
        self.captured = QListWidget()
        lv.addWidget(self.captured, 1)
        clear = QPushButton("Clear captured")
        clear.clicked.connect(self._clear_captured)
        lv.addWidget(clear)

        self.info = QLabel(""); self.info.setWordWrap(True)
        lv.addWidget(self.info)
        root.addWidget(left)

        self.selector = FrameSelector()
        self.selector.frame_captured.connect(self._on_captured)
        root.addWidget(self.selector, 1)
        return w

    # ================= Tab 2: corners + calibrate ========================== #
    def _build_corners_tab(self) -> QWidget:
        w = QWidget()
        root = QHBoxLayout(w)

        left = QWidget(); left.setFixedWidth(230)
        lv = QVBoxLayout(left)

        cam_box = QGroupBox("Camera")
        cb = QVBoxLayout(cam_box)
        self.corner_cam = QComboBox()
        self.corner_cam.currentIndexChanged.connect(self._load_corner_image)
        cb.addWidget(self.corner_cam)
        lv.addWidget(cam_box)

        self.corner_count = QLabel("points: 0 / 0")
        lv.addWidget(self.corner_count)

        auto_all = QPushButton("⚡ Auto-detect ALL cameras")
        auto_all.setToolTip(
            "Find the board on every camera (all extrinsic frames / video in each "
            "camera's folder, median-fused) and place the origin. Then check each "
            "camera: confirm or set the origin, fine-tune if needed, Save.")
        auto_all.clicked.connect(self._auto_detect_all)
        lv.addWidget(auto_all)
        auto = QPushButton("Auto-detect this camera")
        auto.clicked.connect(self._auto_detect)
        lv.addWidget(auto)
        orow = QHBoxLayout()
        ok_origin = QPushButton("✓ Origin OK")
        ok_origin.setToolTip("The GREEN dot is on the agreed origin corner. "
                             "Required on every camera before running.")
        ok_origin.clicked.connect(self._confirm_origin)
        set_origin = QPushButton("Set origin…")
        set_origin.setToolTip("Then click the board corner that is the origin; "
                              "the whole grid is renumbered from it.")
        set_origin.clicked.connect(lambda: self._start_mode("origin"))
        orow.addWidget(ok_origin)
        orow.addWidget(set_origin)
        lv.addLayout(orow)
        four = QPushButton("4-corner mode…")
        four.setToolTip("When auto-detect fails: click the 4 OUTERMOST inner "
                        "corners (any order); all other corners are filled in "
                        "and snapped automatically.")
        four.clicked.connect(lambda: self._start_mode("four"))
        lv.addWidget(four)
        self.auto_status = QLabel("")
        self.auto_status.setWordWrap(True)
        lv.addWidget(self.auto_status)
        rev = QPushButton("↺ Reverse corner order (180°)")
        rev.setToolTip("Flip the origin to the opposite end. Use so the GREEN "
                       "origin corner is the SAME physical corner on every camera "
                       "— required for extrinsics, or the world frame breaks.")
        rev.clicked.connect(lambda: self.picker.reverse_order())
        lv.addWidget(rev)
        rotrow = QHBoxLayout()
        rot_cw = QPushButton("⟳ Rotate 90°")
        rot_cw.setToolTip("Turn the corner numbering a quarter turn clockwise. "
                          "Use when a camera saw the board rotated ~90° so its "
                          "grid is transposed vs the others (rows/cols swapped). "
                          "The dots don't move — only their order/origin.")
        rot_cw.clicked.connect(lambda: self._rotate_corners(True))
        rot_ccw = QPushButton("⟲ Rotate -90°")
        rot_ccw.setToolTip("Turn the corner numbering a quarter turn "
                           "counter-clockwise.")
        rot_ccw.clicked.connect(lambda: self._rotate_corners(False))
        rotrow.addWidget(rot_cw)
        rotrow.addWidget(rot_ccw)
        lv.addLayout(rotrow)
        # order / origin tools of the plain checkerboard; a ChArUco board's corner ids fix
        # the order and the origin, so these are disabled for it
        self._grid_only_buttons = [ok_origin, set_origin, rev, rot_cw, rot_ccw]
        self.snap_chk = QCheckBox("Snap clicks to corner (sub-pixel)")
        self.snap_chk.setChecked(False)
        self.snap_chk.setToolTip("Optional: refine a click to the exact nearby "
                                 "corner. Helps on boards that fill the frame; "
                                 "leave OFF for small/dense boards where it can "
                                 "jump to the wrong corner. Test it on your board.")
        self.snap_chk.toggled.connect(lambda on: setattr(self.picker, "snap_enabled", on))
        lv.addWidget(self.snap_chk)
        clearc = QPushButton("Clear corners")
        clearc.clicked.connect(lambda: self.picker.clear_points())
        lv.addWidget(clearc)
        savep = QPushButton("Save corners for this cam")
        savep.clicked.connect(self._save_points)
        lv.addWidget(savep)

        import_btn = QPushButton("Import intrinsics / calibration…")
        import_btn.setToolTip(
            "Copy an existing intri.yml / extri.yml or Calib.toml into this "
            "project's calibration folder (e.g. from a previous session).")
        import_btn.clicked.connect(self._import_calibration)
        lv.addWidget(import_btn)

        lv.addWidget(QLabel(
            "<small><b>The GREEN dot is the origin (corner 0).</b> It must be the "
            "SAME physical board corner on every camera. Check it, then click "
            "<b>Origin OK</b> — or <b>Set origin…</b> and click the right corner. "
            "The first camera you confirm teaches the others.<br>"
            "Left-click: add · drag: move · right-click: remove · wheel: zoom.</small>"))

        lv.addStretch(1)
        self.invert_z_chk = QCheckBox("Flip Z axis (subject upright)")
        self.invert_z_chk.setToolTip(
            "Flip the world Z direction. Turn ON if the calibrated world comes "
            "out Z-down and the reconstructed person ends up upside-down. Takes "
            "effect on the next Run calibration; also updates the Verify cube.")
        self.invert_z_chk.toggled.connect(self._toggle_invert_z)
        lv.addWidget(self.invert_z_chk)
        run = QPushButton("▶ Run calibration (all cams)")
        run.clicked.connect(self._run_calibration)
        lv.addWidget(run)
        self.calib_log = QPlainTextEdit(); self.calib_log.setReadOnly(True)
        self.calib_log.setMaximumHeight(150)
        lv.addWidget(self.calib_log)
        root.addWidget(left)

        self.picker = CornerPicker()
        self.picker.points_changed.connect(self._on_points_changed)
        self.picker.origin_picked.connect(self._on_origin_picked)
        self.picker.four_clicked.connect(self._on_four_clicked)
        self.picker.point_removed.connect(self._on_point_removed)
        # per camera: {"source": auto|manual|four|adjusted, "origin_confirmed": bool, ...}
        self._corner_meta: dict[int, dict] = {}
        root.addWidget(self.picker, 1)
        return w

    # ================= Tab 3: verify calibration ========================== #
    def _build_verify_tab(self) -> QWidget:
        w = QWidget()
        root = QHBoxLayout(w)
        left = QWidget(); left.setFixedWidth(260)
        lv = QVBoxLayout(left)

        run = QPushButton("✓ Verify calibration (all cameras)")
        run.setToolTip("Triangulate the board corners from every camera and "
                       "measure reprojection error — objective, no assumptions "
                       "about the world origin or square size.")
        run.clicked.connect(self._verify_run)
        lv.addWidget(run)

        self.verify_report = QLabel("Not verified yet.")
        self.verify_report.setWordWrap(True)
        self.verify_report.setStyleSheet("font-family: monospace; font-size: 12px;")
        lv.addWidget(self.verify_report)

        cam_box = QGroupBox("Show camera")
        cb = QVBoxLayout(cam_box)
        self.verify_cam = QComboBox()
        self.verify_cam.currentIndexChanged.connect(self._verify_show)
        cb.addWidget(self.verify_cam)
        lv.addWidget(cam_box)

        self.verify_all = QCheckBox("Show all cameras (grid)")
        self.verify_all.setChecked(True)
        self.verify_all.setToolTip("See every camera at once to spot at a glance "
                                   "which one (if any) doesn't line up.")
        self.verify_all.toggled.connect(self._verify_show)
        lv.addWidget(self.verify_all)
        self.verify_undistort = QCheckBox("Show undistorted image")
        self.verify_undistort.setToolTip("Straight lines (door frames, tiles) should "
                                         "become straight if distortion is right.")
        self.verify_undistort.toggled.connect(self._verify_show)
        lv.addWidget(self.verify_undistort)
        self.verify_cube = QCheckBox("Also draw axes/cube at marked origin")
        self.verify_cube.setChecked(True)  # calibration usually passes; show it by default
        self.verify_cube.toggled.connect(self._verify_show)
        lv.addWidget(self.verify_cube)

        lv.addWidget(QLabel(
            "<small><b>Green</b> = your clicked/marked corners.<br>"
            "<b>Red</b> = the same corners triangulated from all cameras and "
            "reprojected. If green and red overlap, the calibration is consistent."
            "<br><br>Needs each camera's extrinsic frame + saved corners.</small>"))
        lv.addStretch(1)
        self.verify_status = QLabel(""); self.verify_status.setWordWrap(True)
        lv.addWidget(self.verify_status)
        root.addWidget(left)

        self.verify_view = _ZoomView()
        root.addWidget(self.verify_view, 1)
        self._verify_report_data = None   # consistency_report dict
        self._verify_cams = None          # calib per camera
        return w

    def _on_tab_changed(self, idx):
        w = self.tabs.widget(idx)
        if not self.state.project:
            return
        if w is self._verify_tab:
            self._verify_run()
        elif w is self._corners_tab and self.picker._pix_item is None:
            # picker is blank — reload the extrinsic frame in case it was captured
            # after this tab was first shown. (Only when blank, so we never wipe
            # corners you're in the middle of marking.)
            self._load_corner_image()

    def _verify_gather(self):
        """Per-camera (frame_path, corners_2d) from the project; None if incomplete."""
        import numpy as np
        from poseassess.core.calibration import load_clicked_points
        proj = self.state.project
        frames, corners = [], []
        for i in range(1, proj.config.num_cameras + 1):
            d = proj.extrinsic_cam_dir(i)
            jpg = next(iter(sorted(d.glob("*.jpg"))), None)
            # the user's own live hand-marked corners — no cached copy
            js = proj.extrinsic_points_file(i)
            if not js.exists():
                js = next(iter(sorted(d.glob("*.json"))), None)
            if jpg is None or js is None:
                return None, f"cam{i:02d}: missing extrinsic frame or corners"
            frames.append(jpg)
            corners.append(np.asarray(load_clicked_points(js), float))
            from poseassess.core.calibration.extrinsic import load_clicked_ids
            ids_all = getattr(self, "_verify_ids_tmp", None)
            if i == 1:
                self._verify_ids_tmp = ids_all = []
            ids_all.append(load_clicked_ids(js))
        if proj.config.extrinsic_cb().is_charuco:
            # ChArUco: triangulate the corners every camera saw (matched by id)
            ids_all = self._verify_ids_tmp
            if any(x is None for x in ids_all):
                return None, "corners without ChArUco ids - run Auto-detect again"
            common = set(ids_all[0].tolist())
            for x in ids_all[1:]:
                common &= set(x.tolist())
            common = sorted(common)
            if len(common) < 4:
                return None, f"only {len(common)} ChArUco corners seen by every camera"
            sub = []
            for c, x in zip(corners, ids_all):
                m = {int(k): n for n, k in enumerate(x)}
                sub.append(c[[m[k] for k in common]])
            return (frames, sub), None
        # all cameras must have the same number of corners to triangulate
        if len({len(c) for c in corners}) != 1:
            return None, "cameras have different corner counts — re-mark consistently"
        return (frames, corners), None

    def _verify_run(self):
        proj = self.state.project
        if not proj or self.verify_cam.count() == 0:
            return
        calib = next(iter(sorted(proj.calibration_dir.glob("Calib*.toml"))), None)
        if not calib:
            self.verify_report.setText("No Calib.toml — run calibration first.")
            return
        # --- THE cube source of truth: the project's Calib.toml, read fresh. --
        import os, datetime
        from poseassess.core.calib_check import read_calib_for_projection, consistency_report
        try:
            cams = read_calib_for_projection(calib)
        except Exception as e:  # noqa: BLE001
            self.verify_report.setText(f"Cannot read {calib.name}: {e}")
            return
        if not cams:
            self.verify_report.setText(f"{calib.name} has no camera poses.")
            return
        frames = [next(iter(sorted(proj.extrinsic_cam_dir(i).glob("*.jpg"))), None)
                  for i in range(1, len(cams) + 1)]
        self._verify_cams = cams
        self._verify_frames = frames
        mt = datetime.datetime.fromtimestamp(os.path.getmtime(calib)).strftime("%Y-%m-%d %H:%M:%S")

        # Corner QC (numeric verdict + green/red overlay). The live points.json
        # marks are first auto-aligned to the SAME canonical grid order the
        # Calib.toml poses were solved with (auto-detect returns different grid
        # traversals per camera when the board is seen rotated) — otherwise a
        # corner would triangulate against the wrong pose and green/red would fly
        # apart. Pixel positions are untouched; only the 2D<->3D correspondence is
        # resolved. The CUBE itself is drawn straight from Calib.toml regardless.
        rep, corners = None, None
        gathered, err = self._verify_gather()
        if gathered is not None and len(gathered[1]) == len(cams)                 and proj.config.extrinsic_cb().is_charuco:
            try:
                # ids already put every camera in the same order: no alignment needed
                corners = gathered[1]
                rep = consistency_report(cams, corners)
            except Exception:  # noqa: BLE001
                rep, corners = None, None
        elif gathered is not None and len(gathered[1]) == len(cams):
            try:
                from types import SimpleNamespace
                from poseassess.core.calibration.extrinsic import align_extrinsics
                cbn = proj.config.extrinsic_cb()
                intr = {i + 1: SimpleNamespace(K=cams[i]["K"], dist=cams[i]["dist"])
                        for i in range(len(cams))}
                _extr, aligned = align_extrinsics(
                    intr, {i + 1: gathered[1][i] for i in range(len(cams))},
                    cbn.corners_nb, cbn.square_size / 1000.0,
                    invert_z=getattr(cbn, "invert_z", False))
                corners = [aligned[i + 1] for i in range(len(cams))]
                rep = consistency_report(cams, corners)
            except Exception:  # noqa: BLE001
                rep, corners = None, None
        self._verify_report_data = rep
        self._verify_corners = corners

        head = f"<small>cube from <b>{calib.name}</b> · updated {mt}</small><br>"
        if rep is not None:
            color = {"GOOD": "#3ad35a", "CHECK": "#e0a94c", "FAILED": "#e05c5c"}[rep["verdict"]]
            msg = (head +
                f"<b style='color:{color}'>VERDICT: {rep['verdict']}</b><br>"
                f"reproj error: <b>{rep['mean_px']:.2f} px</b> (median {rep['median_px']:.2f}, "
                f"max {rep['max_px']:.2f})<br>"
                f"board flatness: {rep['planarity_mm']:.1f} mm<br>"
                f"corner spacing: {rep['spacing_mm']:.1f} ± {rep['spacing_std_mm']:.1f} mm<br>"
                f"<small>&lt;1 px = excellent · &lt;3 px = good</small>")
        else:
            msg = head + ("<small>Cube drawn from the calibration poses. Corner "
                          "overlay/verdict unavailable"
                          + (f" ({err})" if err else "") + ".</small>")
        self.verify_report.setText(msg)
        self._verify_show()

    def _render_cam(self, idx: int):
        """Draw the calibration cube (straight from Calib.toml) on this frame."""
        import cv2
        import numpy as np
        cam = self._verify_cams[idx]
        frame = self._verify_frames[idx]
        img = cv2.imread(str(frame)) if frame else None
        if img is None:
            img = np.zeros((720, 1280, 3), np.uint8)
            cv2.putText(img, f"cam{idx+1}: no extrinsic frame", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 160, 240), 2, cv2.LINE_AA)
            return img
        if self.verify_undistort.isChecked():
            from poseassess.core.calib_check import undistort
            return undistort(img, cam)
        from poseassess.core.calib_check import draw_overlay, reproject, world_unit_scale
        # Cube = XYZ axes + wireframe cube at the world origin (our calibration
        # puts it at board corner 0), projected with THIS camera's stored
        # K/dist/R/T from Calib.toml. A pure function of the calibration file — it
        # updates whenever Calib.toml changes, nothing cached.
        if self.verify_cube.isChecked():
            sq_mm = self.state.project.config.extrinsic_cb().square_size
            sq = sq_mm / 1000.0 if world_unit_scale(self._verify_cams) == "m" else sq_mm
            img = draw_overlay(img, cam, square_size_world=sq, n_squares=20, draw_cube=True)
        rep = self._verify_report_data
        if rep is not None and self._verify_corners is not None:
            for (gx, gy) in self._verify_corners[idx]:          # green = marked
                cv2.circle(img, (int(gx), int(gy)), 7, (0, 220, 0), 2, cv2.LINE_AA)
            for (rx, ry) in reproject(cam, rep["points_3d"]):   # red = reprojected
                cv2.drawMarker(img, (int(rx), int(ry)), (0, 0, 255),
                               cv2.MARKER_CROSS, 10, 2, cv2.LINE_AA)
        return img

    def _verify_show(self, *_):
        import cv2, numpy as np
        proj = self.state.project
        if not proj or self._verify_cams is None:
            return
        rep = self._verify_report_data
        n = len(self._verify_cams)
        if self.verify_all.isChecked():
            # 3-column grid of every camera, labelled with its reproj error
            cells = []
            for i in range(n):
                c = cv2.resize(self._render_cam(i), (640, 360))
                label = f"cam{i+1}"
                if rep is not None:
                    label += f"  {rep['per_cam_px'][i]:.2f}px"
                    col = (90, 220, 90) if rep["per_cam_px"][i] < 3.0 else (60, 160, 240)
                else:
                    col = (210, 210, 210)
                cv2.putText(c, label, (16, 44),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)
                cells.append(c)
            while len(cells) % 3 != 0:
                cells.append(np.zeros((360, 640, 3), np.uint8))
            rows = [np.hstack(cells[r:r + 3]) for r in range(0, len(cells), 3)]
            self.verify_view.set_bgr(np.vstack(rows))
            self.verify_status.setText(
                f"all {n} cameras" + (f" · overall {rep['mean_px']:.2f} px" if rep else ""))
        else:
            idx = min(self.verify_cam.currentIndex(), n - 1)
            self.verify_view.set_bgr(self._render_cam(idx))
            self.verify_status.setText(
                f"{proj.cam_name(idx + 1)}" +
                (f" · reproj {rep['per_cam_px'][idx]:.2f} px" if rep else ""))

    # ================= shared helpers ====================================== #
    def _cur_cam_frames(self) -> int:
        return self.cam_combo.currentIndex() + 1

    def _is_intrinsic(self) -> bool:
        return self.rb_intri.isChecked()

    def _cam_folder(self, cam: int) -> Path:
        p = self.state.project
        return p.intrinsic_cam_dir(cam) if self._is_intrinsic() else p.extrinsic_cam_dir(cam)

    def _find_video(self, folder: Path):
        for pat in VIDEO_EXTS:
            hits = sorted(folder.glob(pat))
            if hits:
                return hits[0]
        return None

    def _expected_corners(self) -> int:
        p = self.state.project
        if not p:
            return 0
        r, c = p.config.extrinsic_cb().corners_nb
        if p.config.extrinsic_cb().is_charuco:
            # partial ChArUco boards are fine: expect what was detected
            ids = getattr(self, "_charuco_ids", {}).get(self.corner_cam.currentIndex() + 1)
            if ids is not None:
                return len(ids)
        return int(r) * int(c)

    # ================= project change ====================================== #
    def on_project_changed(self, project):
        combos = (self.cam_combo, self.corner_cam, self.verify_cam)
        for combo in combos:
            combo.blockSignals(True); combo.clear()
        if project:
            for i in range(1, project.config.num_cameras + 1):
                self.cam_combo.addItem(project.cam_name(i))
                self.corner_cam.addItem(project.cam_name(i))
                self.verify_cam.addItem(project.cam_name(i))
            self.selector.set_board(project.config.checkerboard.corners_nb,
                                    board=project.config.checkerboard)
            self.invert_z_chk.blockSignals(True)
            self.invert_z_chk.setChecked(
                getattr(project.config.checkerboard, "invert_z", False))
            self.invert_z_chk.blockSignals(False)
        for combo in combos:
            combo.blockSignals(False)
        self._verify_report_data = None
        self.verify_report.setText("Not verified yet. Click 'Verify calibration'.")
        self.verify_view.clear()
        self._reload_video()
        self._load_corner_image()

    # ================= Tab 1 logic ========================================= #
    def _reload_video(self, *_):
        proj = self.state.project
        if not proj or self.cam_combo.count() == 0:
            return
        cam = self._cur_cam_frames()
        folder = self._cam_folder(cam)
        self.selector.set_output_dir(folder)
        b = proj.config.checkerboard if self._is_intrinsic() else proj.config.extrinsic_cb()
        self.selector.set_board(b.corners_nb, board=b)
        vid = self._find_video(folder)
        mode = "intrinsic" if self._is_intrinsic() else "extrinsic"
        if vid:
            self.selector.load_video(vid)
            self.info.setText(f"{proj.cam_name(cam)} · {mode}\nvideo: {vid.name}")
        else:
            self.selector.close_video()
            self.selector.view.setText(f"No video in\n{folder}\n\nUse “Load video manually…”.")
            self.info.setText(f"{proj.cam_name(cam)} · {mode}\nno video in folder")
        self._refresh_captured()

    def _auto_extract_intrinsic(self):
        proj = self.state.project
        if not proj or self.cam_combo.count() == 0:
            return
        cam = self._cur_cam_frames()
        # Auto-extract always writes into the intrinsic folder. Source video:
        # prefer the one you loaded (via "Load video manually…" in Intrinsic
        # mode), else a video already sitting in the intrinsic folder.
        intr_dir = proj.intrinsic_cam_dir(cam)
        video = None
        if self.rb_intri.isChecked():
            video = self.selector.current_video()
        if not video:
            video = self._find_video(intr_dir)
        if not video:
            QMessageBox.warning(
                self, "Auto-extract",
                f"No intrinsic video for {proj.cam_name(cam)}.\n\n"
                f"Switch to Intrinsic mode and use “Load video manually…” to "
                f"pick this camera's checkerboard-waving clip first.")
            return
        self.auto_extract_btn.setEnabled(False)
        self.info.setText(f"scanning {video.name} for board frames…")
        self._ex_worker = _ExtractWorker(
            video, intr_dir, proj.config.checkerboard.corners_nb, max_frames=20, step=15,
            board=proj.config.checkerboard)
        self._ex_worker.log.connect(lambda m: self.info.setText(m))
        self._ex_worker.done.connect(self._on_extract_done)
        self._ex_thread = QThread()
        self._ex_worker.moveToThread(self._ex_thread)
        self._ex_thread.started.connect(self._ex_worker.run)
        self._ex_worker.done.connect(self._ex_thread.quit)
        self._ex_thread.finished.connect(self._ex_thread.deleteLater)
        self._ex_thread.start()

    def _on_extract_done(self, n):
        self.auto_extract_btn.setEnabled(True)
        err = getattr(self._ex_worker, "error", None)
        if err:
            self.info.setText(f"extract failed: {err}")
            QMessageBox.warning(self, "Auto-extract", err)
            return
        self.info.setText(f"extracted {n} intrinsic frames.")
        if self.rb_intri.isChecked():
            self._refresh_captured()

    def _browse_video(self):
        if not self.state.project:
            return
        src, _ = QFileDialog.getOpenFileName(self, "Select video", "",
                                             "Videos (*.mp4 *.MP4 *.avi *.mov *.mkv)")
        if src:
            self.selector.set_output_dir(self._cam_folder(self._cur_cam_frames()))
            self.selector.load_video(Path(src))

    def _on_captured(self, index, path):
        self.info.setText(f"captured frame {index}\n→ {Path(path).name}")
        self._refresh_captured()

    def _refresh_captured(self):
        self.captured.clear()
        proj = self.state.project
        if not proj or self.cam_combo.count() == 0:
            return
        for img in sorted(self._cam_folder(self._cur_cam_frames()).glob("*.jpg")):
            self.captured.addItem(img.name)

    def _clear_captured(self):
        if not self.state.project or self.cam_combo.count() == 0:
            return
        for img in self._cam_folder(self._cur_cam_frames()).glob("*.jpg"):
            img.unlink()
        self._refresh_captured()

    # ================= Tab 2 logic ========================================= #
    def _load_corner_image(self, *_):
        proj = self.state.project
        if not proj or self.corner_cam.count() == 0:
            return
        cam = self.corner_cam.currentIndex() + 1
        charuco = proj.config.extrinsic_cb().is_charuco
        self.picker.allow_add = not charuco
        for b in getattr(self, "_grid_only_buttons", []):
            if b.property("tip0") is None:
                b.setProperty("tip0", b.toolTip())
            b.setEnabled(not charuco)
            b.setToolTip("Not needed with a ChArUco board (corner ids fix the origin)."
                         if charuco else b.property("tip0"))
        folder = proj.extrinsic_cam_dir(cam)
        jpgs = sorted(folder.glob("*.jpg"))
        if not jpgs:
            self.picker._scene.clear()
            self.corner_count.setText("no captured extrinsic frame — capture one first")
            return
        self.picker.load_image(jpgs[0])
        self.picker.set_grid_shape(proj.config.extrinsic_cb().corners_nb)
        # if points already saved, show them
        pts_file = proj.extrinsic_points_file(cam)
        self.auto_status.setText("")
        if pts_file.exists():
            from poseassess.core.calibration import load_clicked_points
            from poseassess.core.calibration.extrinsic import load_points_meta
            from poseassess.core.calibration.extrinsic import load_clicked_ids
            self.picker.set_points([tuple(p) for p in load_clicked_points(pts_file)])
            ids = load_clicked_ids(pts_file)
            self._charuco_ids = getattr(self, "_charuco_ids", {})
            self._charuco_ids[cam] = ids
            meta = load_points_meta(pts_file)
            if ids is not None:
                self._corner_meta[cam] = meta
                self._set_auto_status(
                    f"ChArUco: {len(ids)} corners with ids; origin = corner id 0 "
                    f"({'GREEN dot' if 0 in set(ids.tolist()) else 'outside this view'}) - "
                    "same corner in every camera, nothing to confirm.", "ok")
                self._on_points_changed(len(self.picker.points()))
                return
            if cam not in self._corner_meta:
                # corners saved before this feature (no meta) were placed by hand
                # with the origin chosen deliberately: treat them as confirmed.
                self._corner_meta[cam] = meta or {"source": "manual",
                                                  "origin_confirmed": True}
            m = self._corner_meta[cam]
            if not m.get("origin_confirmed", False):
                self._set_auto_status("Origin not confirmed yet — check the GREEN dot, "
                                      "then Origin OK / Set origin.", "warn")
        self._on_points_changed(len(self.picker.points()))

    def _cur_corner_cam(self) -> int:
        return self.corner_cam.currentIndex() + 1

    def _set_auto_status(self, text: str, level: str = "info"):
        colour = {"ok": "#2e8b57", "warn": "#b8860b", "bad": "#c0392b"}.get(level, "")
        self.auto_status.setText(f"<small><span style='color:{colour}'>{text}</span></small>"
                                 if colour else f"<small>{text}</small>")

    def _auto_detect(self):
        """Version 1 detector on this camera (all its frames + video), with the
        origin placed from the board colour + handedness."""
        proj = self.state.project
        if not proj:
            return
        from poseassess.core.calibration.orchestrator import auto_detect_extrinsic_corners
        cam = self._cur_corner_cam()
        if proj.config.extrinsic_cb().is_charuco:
            r = auto_detect_extrinsic_corners(proj, cam, save=True)
            if r.wrong_board:
                self._wrong_board(r.message)
                return
            if not r.ok:
                self._set_auto_status(r.message + "<br><b>Use 4-corner mode: click the 4 "
                                      "outermost inner corners; the ids are found from the "
                                      "board pattern.</b>", "bad")
                return
            self._load_corner_image()
            self._set_auto_status(r.message + " - saved.", "ok")
            return
        r = auto_detect_extrinsic_corners(proj, cam, save=False)
        if r.wrong_board:
            self._wrong_board(r.message)
            return
        if not r.ok:
            self._set_auto_status(r.message, "bad")
            QMessageBox.information(
                self, "Auto-detect",
                "Board not found automatically on this camera.\n\n"
                "Use 4-corner mode: click the 4 outermost inner corners and the "
                "rest is filled in.")
            return
        self.picker.set_points([tuple(p) for p in r.points])
        self.picker.set_grid_shape(proj.config.extrinsic_cb().corners_nb)
        self._corner_meta[cam] = {"source": "auto", "method": r.method,
                                  "frames_used": r.frames_used,
                                  "origin_confirmed": False}
        self._set_auto_status(
            r.message + ("" if r.origin_confident else
                         "<br><b>Check the GREEN origin, then Origin OK / Set origin.</b>"),
            "ok" if r.origin_confident else "warn")

    def _auto_detect_all(self):
        proj = self.state.project
        if not proj:
            return
        self.calib_log.appendPlainText("=== auto-detecting corners on all cameras ===")
        self._auto_worker = _AutoCornersWorker(proj)
        self._auto_worker.log.connect(self.calib_log.appendPlainText)
        self._auto_worker.done.connect(self._auto_all_done)
        self._auto_thread = QThread()
        self._auto_worker.moveToThread(self._auto_thread)
        self._auto_thread.started.connect(self._auto_worker.run)
        self._auto_worker.done.connect(self._auto_thread.quit)
        self._auto_thread.finished.connect(self._auto_thread.deleteLater)
        self._auto_thread.start()

    def _wrong_board(self, message: str, cams: str = ""):
        """The pictures show another board than the settings: say what to change."""
        self._set_auto_status(message, "bad")
        QMessageBox.warning(self, "Board does not match the settings",
                            (f"{cams}:\n\n" if cams else "") + message)

    def _auto_all_done(self, results):
        proj = self.state.project
        wrong = [r for r in results if r.wrong_board]
        if wrong:
            # usually the same message for every camera: show each text once
            texts: dict[str, list[str]] = {}
            for r in wrong:
                texts.setdefault(r.message, []).append(proj.cam_name(r.camera_index))
            self._load_corner_image()
            self._wrong_board("\n\n".join(f"{', '.join(c)}: {m}" for m, c in texts.items()))
            return
        found = [r for r in results if r.ok]
        missing = [proj.cam_name(r.camera_index) for r in results if not r.ok]
        charuco = proj.config.extrinsic_cb().is_charuco
        for r in found:
            self._corner_meta[r.camera_index] = {"source": "auto", "method": r.method,
                                                 "frames_used": r.frames_used,
                                                 "origin_confirmed": charuco}
        self._load_corner_image()
        msg = f"Board found on {len(found)}/{len(results)} cameras."
        if charuco:
            if missing:
                msg += ("\nNot found: " + ", ".join(missing) + " - pick that camera and use "
                        "4-corner mode (click the 4 outermost inner corners), or bring the "
                        "board closer and capture again.")
            msg += ("\n\nChArUco: the corners are saved with their ids and the origin is "
                    "corner id 0 in every camera. Next: ▶ Run calibration.")
            QMessageBox.information(self, "Auto-detect", msg)
            return
        if missing:
            msg += "\nNot found: " + ", ".join(missing) + " — use 4-corner mode there."
        msg += ("\n\nNow go through the cameras: check the GREEN origin, click "
                "Origin OK (or Set origin…), fine-tune if needed, and Save.")
        QMessageBox.information(self, "Auto-detect", msg)

    def _start_mode(self, mode: str):
        if mode == "origin" and len(self.picker.points()) != self._expected_corners():
            QMessageBox.information(self, "Set origin",
                                    "Detect or mark the full grid first.")
            return
        self.picker.start_click_mode(mode)
        self._set_auto_status(
            "Click the ORIGIN corner of the board…" if mode == "origin"
            else "Click the 4 outermost INNER corners of the board (any order; the "
                 "corners one square in from the board edge)… right-click cancels",
            "warn")

    def _learn_origin_colour(self, pts):
        """Remember the colour of the origin square so the next cameras place
        the origin by themselves."""
        proj = self.state.project
        gray = self.picker.gray_image()
        if not proj or gray is None:
            return
        import numpy as np
        from poseassess.core.calibration.origin import corner_square_colour
        if proj.config.extrinsic_cb().is_charuco:
            return
        colour, contrast = corner_square_colour(gray, np.asarray(pts, float),
                                                proj.config.extrinsic_cb().corners_nb)
        cb = proj.config.checkerboard
        if colour and contrast >= 0.08 and cb.origin_square != colour:
            cb.origin_square = colour
            try:
                proj.save()
            except Exception as e:  # noqa: BLE001
                self.calib_log.appendPlainText(f"could not save project: {e}")
            self.calib_log.appendPlainText(
                f"origin square learned: {colour} (used for the other cameras)")

    def _mark_origin_confirmed(self):
        cam = self._cur_corner_cam()
        meta = self._corner_meta.setdefault(cam, {"source": "manual"})
        meta["origin_confirmed"] = True
        self._learn_origin_colour(self.picker.points())
        self._set_auto_status("Origin confirmed. Fine-tune any corner if needed, "
                              "then Save corners for this cam.", "ok")

    def _confirm_origin(self):
        if len(self.picker.points()) != self._expected_corners():
            QMessageBox.information(self, "Origin", "Detect or mark the full grid first.")
            return
        self._mark_origin_confirmed()

    def _on_origin_picked(self, x, y):
        proj = self.state.project
        if not proj:
            return
        import numpy as np
        from poseassess.core.calibration.origin import reorder_to_corner, z_up
        nb = proj.config.extrinsic_cb().corners_nb
        pts, _ = reorder_to_corner(np.asarray(self.picker.points(), float), nb, (x, y))
        self.picker.set_points([tuple(p) for p in pts])
        self.picker.set_grid_shape(nb)
        self._mark_origin_confirmed()
        if not z_up(pts, nb, getattr(proj.config.checkerboard, "invert_z", False)):
            self.calib_log.appendPlainText(
                f"{proj.cam_name(self._cur_corner_cam())}: with this origin the world Z "
                "axis points DOWN for this view. That is fine if it is your agreed "
                "corner — then turn on 'Flip Z axis'.")

    def _on_four_clicked(self, clicks):
        proj = self.state.project
        gray = self.picker.gray_image()
        if not proj or gray is None:
            return
        from poseassess.core.calibration.board_detect import corners_from_outer4
        from poseassess.core.calibration.charuco import board_mismatch
        from poseassess.core.calibration.orchestrator import board_setting_name
        from poseassess.core.calibration.origin import canonicalize
        cb = proj.config.extrinsic_cb()
        wrong = board_mismatch([gray], cb, where=board_setting_name(proj, True))
        if wrong:
            self._wrong_board(wrong)
            return
        if cb.is_charuco:
            from poseassess.core.calibration.charuco import grid_from_clicks
            try:
                pts, _ = grid_from_clicks(gray, cb, clicks)
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "4-corner mode", f"Could not build the grid: {e}")
                return
            self._four_charuco(gray, pts, cb)
            return
        try:
            pts = corners_from_outer4(gray, cb.corners_nb, clicks)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "4-corner mode", f"Could not build the grid: {e}")
            return
        g = canonicalize(gray, pts, cb.corners_nb, origin_square=cb.origin_square,
                         invert_z=getattr(cb, "invert_z", False))
        self.picker.set_points([tuple(p) for p in g.points])
        self.picker.set_grid_shape(cb.corners_nb)
        self._corner_meta[self._cur_corner_cam()] = {"source": "four",
                                                     "origin_confirmed": False}
        self._set_auto_status("Grid filled from 4 clicks. Check the corners and the "
                              "GREEN origin, then Origin OK / Set origin.", "warn")

    def _on_point_removed(self, idx: int):
        """Keep the ChArUco ids in step when a corner is removed by right-click."""
        proj = self.state.project
        if not proj or not proj.config.extrinsic_cb().is_charuco:
            return
        cam = self._cur_corner_cam()
        ids = getattr(self, "_charuco_ids", {}).get(cam)
        if ids is not None and 0 <= idx < len(ids):
            import numpy as np
            self._charuco_ids[cam] = np.delete(np.asarray(ids), idx)
            self._on_points_changed(len(self.picker.points()))

    def _four_charuco(self, gray, pts, cb):
        """ChArUco board the detector cannot read (too small / blurred markers): the grid
        comes from the 4 clicks, the corner ids from matching the image against the
        printed board (and the markers the detector did read)."""
        from poseassess.core.calibration import charuco as C
        cam = self._cur_corner_cam()
        try:
            known = C.detect_charuco(gray, cb)
        except Exception:  # noqa: BLE001
            known = None
        pts, ids, score, margin = C.ids_from_grid(gray, pts, cb, known=known)
        self.picker.set_points([tuple(p) for p in pts])
        self.picker.set_grid_shape(cb.corners_nb)
        self._charuco_ids = getattr(self, "_charuco_ids", {})
        self._charuco_ids[cam] = ids
        self._corner_meta[cam] = {"source": "four", "method": "charuco-4click",
                                  "match_score": round(score, 3),
                                  "match_margin": round(margin, 3),
                                  "origin_confirmed": True}
        self._on_points_changed(len(pts))
        n_known = 0 if known is None or known.ids is None else len(known.ids)
        sure = margin >= 0.03 or n_known >= 2
        weak = score < C.MATCH_MIN
        self._set_auto_status(
            f"ChArUco grid from 4 clicks: {len(pts)} corners, ids from the board pattern "
            f"(match {score:.2f}, lead {margin:.2f}"
            + (f", {n_known} decoded markers agree" if n_known >= 2 else "") + "). "
            "GREEN = corner id 0. Drag any corner that is off, then Save corners."
            + ("" if not weak else "<br><b>Weak match with the board pattern: the board is "
                                   "too small or blurred in this view, the corners may be "
                                   "off. Check every corner, or record the board closer / "
                                   "at 1280x720.</b>")
            + ("" if sure else "<br><b>Low confidence: check that the GREEN corner is "
                               "the same board corner as in the other cameras.</b>"),
            "ok" if sure and not weak else "warn")

    def _rotate_corners(self, clockwise: bool):
        proj = self.state.project
        if proj:
            # (re)assert the grid shape from the board config before rotating
            if not hasattr(self.picker, "_grid_rows"):
                self.picker.set_grid_shape(proj.config.extrinsic_cb().corners_nb)
        if not self.picker.rotate_90(clockwise):
            QMessageBox.information(
                self, "Rotate 90°",
                f"Rotation needs the full board grid ({self._expected_corners()} "
                "points). Auto-detect or finish marking all corners first.")

    def _on_points_changed(self, n):
        self.corner_count.setText(f"points: {n} / {self._expected_corners()}")

    def _save_points(self):
        proj = self.state.project
        if not proj:
            return
        cam = self.corner_cam.currentIndex() + 1
        pts = self.picker.points()
        if proj.config.extrinsic_cb().is_charuco:
            ids = getattr(self, "_charuco_ids", {}).get(cam)
            if ids is None or len(ids) != len(pts):
                QMessageBox.warning(self, "Save corners",
                                    "ChArUco corners need their ids: run Auto-detect or "
                                    "4-corner mode (corners can be dragged, but not added "
                                    "or removed by hand).")
                return
            import datetime
            meta = dict(self._corner_meta.get(cam) or {})
            meta.update(source="adjusted" if self.picker.user_edited else meta.get("source", "auto"),
                        origin_confirmed=True, reviewed=True,
                        saved_at=datetime.datetime.now().isoformat(timespec="seconds"))
            save_clicked_points(proj.extrinsic_points_file(cam), pts, meta=meta, ids=ids)
            self.picker.user_edited = False
            self.calib_log.appendPlainText(
                f"saved {len(pts)} ChArUco corners for {proj.cam_name(cam)}")
            return
        expected = self._expected_corners()
        if len(pts) != expected:
            QMessageBox.warning(
                self, "Save corners",
                f"Have {len(pts)} points but board needs {expected}. "
                f"Add/remove points to match before saving.")
            return
        meta = dict(self._corner_meta.get(cam, {"source": "manual"}))
        if self.picker.user_edited and meta.get("source") in ("auto", "four"):
            meta["source"] = "adjusted"
        if not meta.get("origin_confirmed", False):
            ans = QMessageBox.question(
                self, "Save corners",
                "The origin of this camera has not been confirmed.\n\n"
                "Is the GREEN dot on the agreed origin corner?",
                QMessageBox.Yes | QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
            self._mark_origin_confirmed()
            meta["origin_confirmed"] = True
        import datetime
        meta["reviewed"] = True
        meta["saved_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        self._corner_meta[cam] = meta
        save_clicked_points(proj.extrinsic_points_file(cam), pts, meta=meta)
        self.picker.user_edited = False
        self.calib_log.appendPlainText(
            f"saved {len(pts)} corners for {proj.cam_name(cam)} ({meta.get('source')})")

    def _import_calibration(self):
        proj = self.state.project
        if not proj:
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, "Import calibration files", "",
            "Calibration (*.yml *.toml);;All files (*.*)")
        if not files:
            return
        import shutil
        proj.calibration_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for f in files:
            src = Path(f)
            # normalize common names so downstream stages find them
            name = src.name
            low = name.lower()
            if low.endswith(".toml"):
                dst = proj.calibration_dir / ("Calib.toml" if "calib" in low else name)
            elif "intri" in low:
                dst = proj.intri_yml
            elif "extri" in low:
                dst = proj.extri_yml
            else:
                dst = proj.calibration_dir / name
            shutil.copy(src, dst)
            copied.append(dst.name)
        self.calib_log.appendPlainText(f"imported: {', '.join(copied)}")
        QMessageBox.information(self, "Import", f"Imported: {', '.join(copied)}")

    def _toggle_invert_z(self, on):
        proj = self.state.project
        if not proj:
            return
        proj.config.checkerboard.invert_z = bool(on)
        try:
            proj.save()
        except Exception as e:  # noqa: BLE001
            self.calib_log.appendPlainText(f"could not save project: {e}")
        # apply instantly if a calibration already exists: re-solve extrinsics
        # only (fast, no intrinsic recompute) and patch Calib.toml, then refresh
        # the Verify cube. If there's no Calib.toml yet it just takes effect on
        # the next full Run calibration.
        try:
            from poseassess.core.calibration.orchestrator import resolve_extrinsics_only
            resolve_extrinsics_only(proj, progress=self.calib_log.appendPlainText)
            self._verify_run()
        except FileNotFoundError:
            self.calib_log.appendPlainText(
                "Flip Z will apply on the next Run calibration.")
        except Exception as e:  # noqa: BLE001
            self.calib_log.appendPlainText(f"Flip Z: {e}")

    def _run_calibration(self):
        proj = self.state.project
        if not proj:
            return
        from poseassess.core.calibration.extrinsic import load_points_meta
        unconfirmed = []
        for i in range(1, proj.config.num_cameras + 1):
            f = proj.extrinsic_points_file(i)
            meta = load_points_meta(f) if f.exists() else {}
            if meta and not meta.get("origin_confirmed", False):
                unconfirmed.append(proj.cam_name(i))
        if unconfirmed:
            QMessageBox.warning(
                self, "Run calibration",
                "Confirm the origin on these cameras first (check the GREEN dot, "
                "Origin OK, Save):\n" + ", ".join(unconfirmed))
            return
        self.calib_log.appendPlainText("=== running calibration ===")
        self._worker = _CalibWorker(proj)
        self._worker.log.connect(self.calib_log.appendPlainText)
        self._worker.done.connect(self._calib_done)
        self._thread = QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.done.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _calib_done(self, ok, msg):
        self.calib_log.appendPlainText(("OK: " if ok else "FAILED: ") + msg)
        if ok:
            # the calibration/ folder just changed on disk — refresh Verify from
            # it so the cube/verdict reflect the new Calib.toml immediately.
            self._verify_run()
            report = None
            try:
                from poseassess.core.calibration.orchestrator import assess_project_calibration
                report = assess_project_calibration(self.state.project)
                self.calib_log.appendPlainText("--- review ---")
                for ln in report.summary_lines():
                    self.calib_log.appendPlainText(ln)
            except Exception as e:  # noqa: BLE001
                self.calib_log.appendPlainText(f"review: {type(e).__name__}: {e}")
            if report is None:
                QMessageBox.information(self, "Calibration", msg)
            elif report.level == "green":
                QMessageBox.information(
                    self, "Calibration — all GREEN",
                    msg + "\n\n" + "\n".join(report.summary_lines()) +
                    "\n\nAll cameras pass. Check the cubes in Verify and you're done.")
            else:
                bad = [f"cam{c.camera_index:02d}" for c in report.cameras if c.level != "green"]
                QMessageBox.warning(
                    self, f"Calibration — {report.level.upper()}",
                    msg + "\n\n" + "\n".join(report.summary_lines()) +
                    "\n\nFine-tune the corners of: " + (", ".join(bad) or "(see board metrics)") +
                    "\nthen Save and Run again.")
        else:
            QMessageBox.critical(self, "Calibration failed", msg)
