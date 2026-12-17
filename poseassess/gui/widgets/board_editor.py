"""Editor for one calibration board (plain checkerboard or ChArUco)."""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QSpinBox,
                               QStackedWidget, QVBoxLayout, QWidget)

from poseassess.core.project import CheckerboardConfig

DICTS = ["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_5X5_50", "DICT_5X5_100",
         "DICT_6X6_50", "DICT_6X6_250", "DICT_ARUCO_ORIGINAL"]


def _row(*widgets) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        h.addWidget(QLabel(x) if isinstance(x, str) else x)
    h.addStretch(1)
    return w


class BoardEditor(QWidget):
    """Board type + geometry. ChArUco is entered as printed: columns x rows of squares,
    square and marker size (mm), dictionary, first marker id."""
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.type_combo = QComboBox()
        self.type_combo.addItem("Checkerboard (plain)", "checkerboard")
        self.type_combo.addItem("ChArUco (checkerboard + ArUco markers)", "charuco")
        self.type_combo.setToolTip(
            "ChArUco: every corner has an id, so a partly visible board still works and the "
            "origin is the same physical corner in every camera (no origin to confirm).")
        v.addWidget(self.type_combo)
        self.stack = QStackedWidget()
        v.addWidget(self.stack)

        # plain checkerboard: inner corners
        self.corners_h = QSpinBox(); self.corners_h.setRange(2, 30); self.corners_h.setValue(4)
        self.corners_w = QSpinBox(); self.corners_w.setRange(2, 30); self.corners_w.setValue(7)
        self.stack.addWidget(_row("Inner corners H", self.corners_h, "W", self.corners_w))

        # ChArUco: squares + marker + dictionary
        self.cols = QSpinBox(); self.cols.setRange(3, 40); self.cols.setValue(7)
        self.rows = QSpinBox(); self.rows.setRange(3, 40); self.rows.setValue(5)
        self.marker = QDoubleSpinBox(); self.marker.setRange(0, 1000); self.marker.setDecimals(1)
        self.marker.setSuffix(" mm"); self.marker.setSpecialValueText("auto (0.75 x square)")
        self.dict_combo = QComboBox(); self.dict_combo.addItems(DICTS)
        self.dict_combo.setEditable(True)
        self.id_offset = QSpinBox(); self.id_offset.setRange(0, 1000)
        ch = QWidget()
        cv = QVBoxLayout(ch); cv.setContentsMargins(0, 0, 0, 0)
        cv.addWidget(_row("Squares columns", self.cols, "x rows", self.rows))
        cv.addWidget(_row("Marker", self.marker, "Dictionary", self.dict_combo,
                          "First id", self.id_offset))
        self.stack.addWidget(ch)

        self.square = QDoubleSpinBox(); self.square.setRange(1, 1000); self.square.setValue(60.0)
        self.square.setSuffix(" mm"); self.square.setDecimals(2)
        v.addWidget(_row("Square size", self.square))
        self.hint = QLabel(""); self.hint.setWordWrap(True)
        v.addWidget(self.hint)

        self.type_combo.currentIndexChanged.connect(self._type_changed)
        for w in (self.corners_h, self.corners_w, self.cols, self.rows, self.marker,
                  self.square, self.id_offset):
            w.valueChanged.connect(self._update_hint)
        self.dict_combo.currentTextChanged.connect(self._update_hint)
        self._type_changed()

    def _type_changed(self, *_):
        self.stack.setCurrentIndex(1 if self.type_combo.currentData() == "charuco" else 0)
        self._update_hint()

    def _update_hint(self, *_):
        cb = self.board()
        if cb.is_charuco:
            from poseassess.core.calibration.charuco import draw_board_pdf_hint
            self.hint.setText(f"<small>{draw_board_pdf_hint(cb)} - "
                              f"{cb.corners_nb[0] * cb.corners_nb[1]} corners; origin = "
                              f"corner id 0 (next to marker {cb.id_offset})</small>")
        else:
            self.hint.setText(f"<small>{cb.corners_nb[0]} x {cb.corners_nb[1]} inner corners "
                              f"= {cb.corners_nb[0] + 1} x {cb.corners_nb[1] + 1} squares</small>")
        self.changed.emit()

    def board(self, base: CheckerboardConfig | None = None) -> CheckerboardConfig:
        """The edited board; other fields (invert_z, origin_square) come from `base`."""
        base = base or CheckerboardConfig()
        if self.type_combo.currentData() == "charuco":
            return replace(base, board_type="charuco",
                           corners_nb=[self.rows.value() - 1, self.cols.value() - 1],
                           square_size=self.square.value(), marker_size=self.marker.value(),
                           aruco_dict=self.dict_combo.currentText().strip() or "DICT_4X4_50",
                           id_offset=self.id_offset.value())
        return replace(base, board_type="checkerboard",
                       corners_nb=[self.corners_h.value(), self.corners_w.value()],
                       square_size=self.square.value())

    def set_board(self, cb: CheckerboardConfig) -> None:
        self.type_combo.setCurrentIndex(1 if cb.is_charuco else 0)
        r, c = int(cb.corners_nb[0]), int(cb.corners_nb[1])
        self.corners_h.setValue(r)
        self.corners_w.setValue(c)
        self.rows.setValue(r + 1)
        self.cols.setValue(c + 1)
        self.square.setValue(float(cb.square_size))
        self.marker.setValue(float(cb.marker_size))
        self.dict_combo.setCurrentText(cb.aruco_dict)
        self.id_offset.setValue(int(cb.id_offset))
        self._type_changed()
