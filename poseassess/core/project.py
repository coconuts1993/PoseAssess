"""Project / workspace model for PoseAssess.

A *project* is a single capture session for one subject: a workspace folder
holding calibration data, the multi-camera trial videos, and every
intermediate + final artifact of the pipeline
(2D keypoints -> 3D points -> OpenSim joint angles).

This module has NO heavy dependencies (only the standard library + tomli_w),
so it can be imported and tested without OpenCV / MediaPipe / Pose2Sim
installed. All pipeline stages read their paths from a `Project` instance.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

# tomllib is stdlib on 3.11+; fall back to the `tomli` backport otherwise.
if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

try:
    import tomli_w
except ImportError:  # pragma: no cover - writing needs the dep, reading does not
    tomli_w = None


PROJECT_FILE = "project.toml"
CONFIG_FILE = "Config.toml"  # Pose2Sim config, kept in the workspace root


# --------------------------------------------------------------------------- #
# Configuration dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class CheckerboardConfig:
    """Chessboard used for camera calibration.

    `corners_nb` is [rows, cols] of *inner* corners (Pose2Sim / OpenCV convention:
    for an 8x6 squares board that is [7, 5]). `square_size` in millimetres.
    """
    corners_nb: list[int] = field(default_factory=lambda: [4, 3])
    square_size: float = 135.0  # mm
    # Flip the world Z axis (negates the board-X object coordinate, like the old
    # add-on's `invert_extri_cal`). Use when the calibrated world comes out with Z
    # pointing DOWN, so the reconstructed subject ends up upside-down.
    invert_z: bool = False
    # Colour of the board square diagonally inside the origin corner ("dark" or
    # "light"; "" = not yet known). Learned the first time the operator confirms
    # the origin on one camera, then used to place the origin automatically on
    # the others (works for boards with one odd and one even corner count).
    origin_square: str = ""
    # Calibration target: "checkerboard" (default) or "charuco".
    board_type: str = "checkerboard"
    # ChArUco only. The board has (corners_nb[1] + 1) x (corners_nb[0] + 1) squares
    # (columns x rows, as printed: OpenCV CharucoBoard((cols, rows), ...)).
    # `marker_size` in mm, 0 = 0.75 x square_size; `aruco_dict` an OpenCV predefined
    # dictionary name; `id_offset` = id of the first marker (several boards from one
    # dictionary). The ChArUco corner ids fix the origin (corner 0) and the axes in every
    # camera, so no origin has to be confirmed by hand.
    marker_size: float = 0.0
    aruco_dict: str = "DICT_4X4_50"
    id_offset: int = 0

    @property
    def is_charuco(self) -> bool:
        return str(self.board_type).lower() == "charuco"

    @property
    def squares(self) -> tuple[int, int]:
        """(columns, rows) of squares of a ChArUco board."""
        return int(self.corners_nb[1]) + 1, int(self.corners_nb[0]) + 1

    @property
    def marker_mm(self) -> float:
        return float(self.marker_size) if self.marker_size > 0 else 0.75 * float(self.square_size)

    @classmethod
    def from_dict(cls, cb: dict, default: "CheckerboardConfig | None" = None) -> "CheckerboardConfig":
        base = default or cls()
        return cls(
            corners_nb=list(cb.get("corners_nb", base.corners_nb)),
            square_size=float(cb.get("square_size", base.square_size)),
            invert_z=bool(cb.get("invert_z", base.invert_z)),
            origin_square=str(cb.get("origin_square", base.origin_square)),
            board_type=str(cb.get("board_type", base.board_type)),
            marker_size=float(cb.get("marker_size", base.marker_size)),
            aruco_dict=str(cb.get("aruco_dict", base.aruco_dict)),
            id_offset=int(cb.get("id_offset", base.id_offset)),
        )


@dataclass
class ProjectConfig:
    """Everything the app needs to know about a capture session.

    Serialized to `project.toml` in the workspace root. Kept deliberately flat
    and human-editable.
    """
    name: str = "untitled"
    num_cameras: int = 6
    frame_rate: int = 60           # Hz
    resolution: int = 1080         # vertical px, informational

    # Pluggable backends, resolved against the plugin registry by name.
    pose2d_backend: str = "mediapipe"
    pose3d_backend: str = "pose2sim"

    # Skeleton / model the whole chain is wired for.
    pose_model: str = "BODY_25B"

    checkerboard: CheckerboardConfig = field(default_factory=CheckerboardConfig)
    # Optional second board for the extrinsic (scene) calibration, e.g. a small ChArUco
    # for the intrinsics and a large one on the floor for the extrinsics. Used only when
    # `separate_extrinsic_board`; otherwise `checkerboard` serves both steps.
    separate_extrinsic_board: bool = False
    extrinsic_board: CheckerboardConfig = field(default_factory=CheckerboardConfig)

    def extrinsic_cb(self) -> CheckerboardConfig:
        """The board of the extrinsic step. The world-frame options (`invert_z`,
        `origin_square`) always live on `checkerboard`."""
        if not self.separate_extrinsic_board:
            return self.checkerboard
        eb = self.extrinsic_board
        eb.invert_z = self.checkerboard.invert_z
        return eb

    # Optional external tool paths (filled in by the user in settings).
    openpose_dir: str = ""         # folder containing OpenPoseDemo.exe
    opensim_cmd: str = ""          # path to opensim-cmd.exe
    osim_model: str = ""           # path to the .osim model file

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ProjectConfig":
        d = dict(d)
        cb = d.pop("checkerboard", None)
        eb = d.pop("extrinsic_board", None)
        cfg = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if isinstance(cb, dict):
            cfg.checkerboard = CheckerboardConfig.from_dict(cb)
        if isinstance(eb, dict):
            cfg.extrinsic_board = CheckerboardConfig.from_dict(eb)
        return cfg


# --------------------------------------------------------------------------- #
# Project (workspace layout + lifecycle)
# --------------------------------------------------------------------------- #
class Project:
    """Owns a workspace folder and exposes every path the pipeline needs.

    Layout follows the Pose2Sim 0.10 convention so its pipeline functions work
    when run with the project root as CWD::

        <root>/
        ├── project.toml                    app config (this module)
        ├── Config.toml                     Pose2Sim config (generated)
        ├── calibration/
        │   ├── intrinsics/camNN/           frames for intrinsic calibration
        │   ├── extrinsics/camNN/           extrinsic frame + clicked points.json
        │   ├── intri.yml / extri.yml       our OpenCV calibration (easymocap fmt)
        │   └── Calib.toml                  Pose2Sim calibration (converted)
        ├── videos/                         trial videos: cam01.mp4 ... camNN.mp4
        ├── pose/camNN_json/                2D keypoints, OpenPose json format
        ├── pose-3d/                        triangulated + filtered 3D (.trc/.c3d)
        ├── kinematics/                     OpenSim scaled model + IK (.mot)
        └── logs/
    """

    def __init__(self, root: str | Path, config: Optional[ProjectConfig] = None):
        self.root = Path(root).resolve()
        self.config = config or ProjectConfig()

    # ---- path properties ------------------------------------------------- #
    @property
    def project_file(self) -> Path:
        return self.root / PROJECT_FILE

    @property
    def config_file(self) -> Path:
        return self.root / CONFIG_FILE

    @property
    def calibration_dir(self) -> Path:
        return self.root / "calibration"

    @property
    def intrinsic_frames_dir(self) -> Path:
        """Pose2Sim reads intrinsic checkerboard frames from here (per camera)."""
        return self.calibration_dir / "intrinsics"

    @property
    def extrinsic_frames_dir(self) -> Path:
        """Extrinsic scene frame + our clicked points.json per camera."""
        return self.calibration_dir / "extrinsics"

    @property
    def intri_yml(self) -> Path:
        return self.calibration_dir / "intri.yml"

    @property
    def extri_yml(self) -> Path:
        return self.calibration_dir / "extri.yml"

    @property
    def calib_toml(self) -> Path:
        return self.calibration_dir / "Calib.toml"

    @property
    def videos_dir(self) -> Path:
        return self.root / "videos"

    @property
    def pose2d_dir(self) -> Path:
        return self.root / "pose"

    @property
    def pose3d_dir(self) -> Path:
        return self.root / "pose-3d"

    @property
    def kinematics_dir(self) -> Path:
        return self.root / "kinematics"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    # ---- per-camera helpers ---------------------------------------------- #
    def cam_name(self, index: int) -> str:
        """1-based camera folder name, e.g. index 1 -> 'cam01'."""
        return f"cam{index:02d}"

    def video_file(self, index: int, ext: str = "mp4") -> Path:
        return self.videos_dir / f"{self.cam_name(index)}.{ext}"

    def intrinsic_cam_dir(self, index: int) -> Path:
        return self.intrinsic_frames_dir / self.cam_name(index)

    def extrinsic_cam_dir(self, index: int) -> Path:
        return self.extrinsic_frames_dir / self.cam_name(index)

    def extrinsic_points_file(self, index: int) -> Path:
        return self.extrinsic_cam_dir(index) / "points.json"

    def pose2d_cam_dir(self, index: int) -> Path:
        """OpenPose-style json output dir for camera `index` (Pose2Sim: pose/camNN_json/)."""
        return self.pose2d_dir / f"{self.cam_name(index)}_json"

    def all_dirs(self) -> list[Path]:
        return [
            self.calibration_dir,
            self.intrinsic_frames_dir,
            self.extrinsic_frames_dir,
            self.videos_dir,
            self.pose2d_dir,
            self.pose3d_dir,
            self.kinematics_dir,
            self.logs_dir,
        ]

    # ---- lifecycle ------------------------------------------------------- #
    def create(self, exist_ok: bool = True) -> "Project":
        """Create the workspace folder tree and write project.toml."""
        self.root.mkdir(parents=True, exist_ok=exist_ok)
        for d in self.all_dirs():
            d.mkdir(parents=True, exist_ok=True)
        # Per-camera calibration folders.
        for i in range(1, self.config.num_cameras + 1):
            self.intrinsic_cam_dir(i).mkdir(parents=True, exist_ok=True)
            self.extrinsic_cam_dir(i).mkdir(parents=True, exist_ok=True)
        self.save()
        return self

    def save(self) -> None:
        """Persist project.toml."""
        if tomli_w is None:
            raise RuntimeError("tomli-w is required to save projects (pip install tomli-w)")
        data = self.config.to_dict()
        with open(self.project_file, "wb") as f:
            tomli_w.dump(data, f)

    @classmethod
    def load(cls, root: str | Path) -> "Project":
        """Load an existing workspace from its project.toml."""
        root = Path(root)
        pf = root / PROJECT_FILE
        if not pf.exists():
            raise FileNotFoundError(f"No {PROJECT_FILE} found in {root}")
        with open(pf, "rb") as f:
            data = tomllib.load(f)
        return cls(root, ProjectConfig.from_dict(data))

    @classmethod
    def is_project(cls, root: str | Path) -> bool:
        return (Path(root) / PROJECT_FILE).exists()

    def __repr__(self) -> str:
        return f"<Project {self.config.name!r} cams={self.config.num_cameras} root={self.root}>"
