# -*- coding: utf-8 -*-
"""
双目 webcam 实时动作捕捉（2D 骨架 + 双目三角化 3D）

子命令
  list        检测本机可用摄像头
  intrinsic   第 1 步：每台相机单独实时标定内参（cam1、cam2 ... 各做一次）
  extrinsic   第 2 步：N 台相机外参（固定内参，两两标定 + 联合优化），输出 Pose2Sim 格式 Calib.toml
  run         实时运行：两路 2D 骨架 -> 三角化 3D -> 平滑 -> 关节角

用法示例（在 E:\\PoseAssess_Portable\\venv 的 python 下运行，见 README.md）
  python stereo_mocap.py list
  python stereo_mocap.py intrinsic --cam 0 --name cam1
  python stereo_mocap.py intrinsic --cam 1 --name cam2
  python stereo_mocap.py extrinsic --cams 0 1 --names cam1 cam2
  python stereo_mocap.py run --cams 0 1 --calib calib_stereo.toml
  python stereo_mocap.py run --cams a.mp4 b.mp4 --calib Calib.toml --calib-cams cam_1 cam_2
"""
import argparse
import csv
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = HERE / "models"  # 4 个 onnx 放在脚本旁的 models\；没有则用 PoseAssess 便携包里的
if not DEFAULT_MODEL_DIR.exists():
    DEFAULT_MODEL_DIR = Path(r"E:\PoseAssess_Portable\poseassess\rtmlib\hub\checkpoints")

MODELS = {
    # mode: (detector onnx, det input, pose onnx, pose input (w,h))
    "lightweight": ("yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx", (416, 416),
                    "rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.onnx", (192, 256)),
    "balanced": ("yolox_m_8xb8-300e_humanart-c2c7a14a.onnx", (640, 640),
                 "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx", (192, 256)),
}

# ---------------------------------------------------------------- HALPE-26
KP_NAMES = ["Nose", "LEye", "REye", "LEar", "REar", "LShoulder", "RShoulder", "LElbow", "RElbow",
            "LWrist", "RWrist", "LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle", "Head", "Neck",
            "Hip", "LBigToe", "RBigToe", "LSmallToe", "RSmallToe", "LHeel", "RHeel"]
K = {n: i for i, n in enumerate(KP_NAMES)}
BONES = [("Head", "Neck"), ("Neck", "Hip"), ("Neck", "LShoulder"), ("Neck", "RShoulder"),
         ("LShoulder", "LElbow"), ("LElbow", "LWrist"), ("RShoulder", "RElbow"), ("RElbow", "RWrist"),
         ("Hip", "LHip"), ("Hip", "RHip"), ("LHip", "LKnee"), ("LKnee", "LAnkle"),
         ("RHip", "RKnee"), ("RKnee", "RAnkle"), ("LAnkle", "LHeel"), ("LAnkle", "LBigToe"),
         ("LBigToe", "LSmallToe"), ("RAnkle", "RHeel"), ("RAnkle", "RBigToe"), ("RBigToe", "RSmallToe"),
         ("Nose", "LEye"), ("Nose", "REye"), ("LEye", "LEar"), ("REye", "REar")]
BONE_IDX = [(K[a], K[b]) for a, b in BONES]
LEFT = {i for n, i in K.items() if n.startswith("L")}
RIGHT = {i for n, i in K.items() if n.startswith("R")}


def kp_color(i):
    return (255, 160, 0) if i in LEFT else (0, 140, 255) if i in RIGHT else (80, 230, 80)


# ================================================================ cameras
def open_camera(src, width, height, fps, backend="dshow"):
    """src: int 索引或视频文件路径"""
    if isinstance(src, int):
        api = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[backend]
        # 打开时就传 MJPG/分辨率：OpenCV 5 的 DSHOW 打开后再 set FOURCC 不生效（停在 YUY2，720p 只有 7–12 fps）
        cap = cv2.VideoCapture(src, api, [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"),
                                          cv2.CAP_PROP_FRAME_WIDTH, width, cv2.CAP_PROP_FRAME_HEIGHT, height,
                                          cv2.CAP_PROP_FPS, fps])
        if not cap.isOpened():
            return None
        # 打开后不要再 set 分辨率/FOURCC：DSHOW 会重新协商回 YUY2
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    cap = cv2.VideoCapture(str(src))
    return cap if cap.isOpened() else None


def parse_src(s):
    return int(s) if str(s).isdigit() else s


class LiveGrabber(threading.Thread):
    """后台线程不停抓帧，只保留最新一帧（webcam 用，最小延迟）"""

    def __init__(self, cap, name):
        super().__init__(daemon=True)
        self.cap, self.name = cap, name
        self.lock = threading.Lock()
        self.frame, self.ts, self.seq = None, 0.0, 0
        self.running = True
        self.fps_counter = []

    def run(self):
        while self.running:
            ok, f = self.cap.read()
            t = time.perf_counter()
            if not ok:
                time.sleep(0.005)
                continue
            with self.lock:
                self.frame, self.ts, self.seq = f, t, self.seq + 1
            self.fps_counter.append(t)
            if len(self.fps_counter) > 60:
                self.fps_counter.pop(0)

    def latest(self):
        with self.lock:
            return self.frame, self.ts, self.seq

    def cam_fps(self):
        c = self.fps_counter
        return (len(c) - 1) / (c[-1] - c[0]) if len(c) > 2 and c[-1] > c[0] else 0.0

    def stop(self):
        self.running = False


class FrameSource:
    """统一接口：webcam（取最新帧，异步）或视频文件（逐帧同步读取）"""

    def __init__(self, srcs, width, height, fps, backend, video_step=1):
        self.live = all(isinstance(s, int) for s in srcs)
        self.caps, self.grabbers = [], []
        self.video_step = video_step
        for s in srcs:
            cap = open_camera(s, width, height, fps, backend)
            if cap is None:
                raise RuntimeError(f"无法打开摄像头/视频: {s}")
            self.caps.append(cap)
        if self.live:
            for i, cap in enumerate(self.caps):
                g = LiveGrabber(cap, f"cam{i}")
                g.start()
                self.grabbers.append(g)
            t0 = time.time()
            while any(g.latest()[0] is None for g in self.grabbers):
                if time.time() - t0 > 8:
                    raise RuntimeError("摄像头 8 秒内没有出帧")
                time.sleep(0.02)
        self.last_seq = [0] * len(srcs)

    def read(self):
        """返回 (frames, timestamps) 或 None（视频结束）"""
        if self.live:
            # 等两路都有新帧，避免重复处理同一帧
            t0 = time.perf_counter()
            while True:
                got = [g.latest() for g in self.grabbers]
                if all(s > ls for (_, _, s), ls in zip(got, self.last_seq)) or time.perf_counter() - t0 > 0.1:
                    break
                time.sleep(0.001)
            self.last_seq = [s for _, _, s in got]
            return [f for f, _, _ in got], [t for _, t, _ in got]
        frames = []
        for cap in self.caps:
            for _ in range(self.video_step - 1):
                cap.grab()
            ok, f = cap.read()
            if not ok:
                return None
            frames.append(f)
        t = time.perf_counter()
        return frames, [t] * len(frames)

    def info(self):
        out = []
        for cap in self.caps:
            out.append((int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        cap.get(cv2.CAP_PROP_FPS)))
        return out

    def close(self):
        for g in self.grabbers:
            g.stop()
        for cap in self.caps:
            cap.release()


def cmd_list(args):
    names = []
    try:
        import subprocess
        ps = ("Get-CimInstance Win32_PnPEntity | ? { $_.PNPClass -in 'Camera','Image' -or $_.Service -eq 'usbvideo' }"
              " | % { $_.Name }")
        names = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                               timeout=20).stdout.split("\n")
        names = [n.strip() for n in names if n.strip()]
    except Exception:
        pass
    print("系统摄像头设备:", names if names else "（未发现 USB/UVC 摄像头）")
    print(f"按索引探测（backend={args.backend}，请求 {args.width}x{args.height}@{args.fps}）:")
    found = []
    for i in range(args.max_index):
        cap = open_camera(i, args.width, args.height, args.fps, args.backend)
        if cap is None:
            continue
        frames = [cap.read()[1] for _ in range(10)]
        f = frames[-1]
        if f is None:
            print(f"  [{i}] 能打开但读不到帧")
            cap.release()
            continue
        t0 = time.perf_counter()
        n = 0
        while time.perf_counter() - t0 < 1.0:
            if cap.read()[0]:
                n += 1
        mean = float(f.mean())
        note = "  <- 画面全黑，可能是虚拟摄像头(如 GoPro Webcam 未连相机)" if mean < 2 else ""
        print(f"  [{i}] {f.shape[1]}x{f.shape[0]}  实测 ~{n} fps  亮度均值 {mean:.0f}{note}")
        cv2.imwrite(str(HERE / f"probe_cam{i}.jpg"), f)
        if mean >= 2:
            found.append(i)
        cap.release()
    print("可用（有画面）的索引:", found if found else "无")
    if len(found) >= 2:
        print(f"→ 下一步: python stereo_mocap.py intrinsic --cam {found[0]} --name cam1")


# ================================================================ calibration I/O
def load_calib(path, cam_keys=None):
    """读 Pose2Sim 格式 Calib.toml，返回 [dict(K, dist, R, t, size, name)]"""
    import toml
    d = toml.load(path)
    keys = [k for k in d if isinstance(d[k], dict) and "matrix" in d[k]]
    if cam_keys:
        keys = cam_keys
    cams = []
    for k in keys:
        c = d[k]
        R, _ = cv2.Rodrigues(np.array(c["rotation"], dtype=np.float64))
        cams.append(dict(name=k, K=np.array(c["matrix"], dtype=np.float64),
                         dist=np.array(c["distortions"], dtype=np.float64),
                         R=R, t=np.array(c["translation"], dtype=np.float64).reshape(3, 1),
                         size=c.get("size"), fisheye=bool(c.get("fisheye", False))))
    return cams


def _dist_out(dist):
    """k4 模型（k3=0）只写 4 个系数（Pose2Sim 兼容）；k5 / rational 写全部系数（本程序可读，Pose2Sim 只认前 4 个）"""
    d = np.ravel(dist).astype(float)
    if len(d) > 4 and np.allclose(d[4:], 0):
        d = d[:4]
    return d


def save_calib(path, cams, meta=None):
    lines = []
    for i, c in enumerate(cams):
        rvec = cv2.Rodrigues(c["R"])[0].ravel().tolist()
        lines += [f"[cam_{i + 1}]", f'name = "{c.get("name", i + 1)}"',
                  f"size = [ {float(c['size'][0])}, {float(c['size'][1])},]",
                  "matrix = [ " + ", ".join("[ " + ", ".join(repr(float(v)) for v in row) + ",]" for row in c["K"]) + ",]",
                  "distortions = [ " + ", ".join(repr(float(v)) for v in _dist_out(c["dist"])) + ",]",
                  "rotation = [ " + ", ".join(repr(float(v)) for v in rvec) + ",]",
                  "translation = [ " + ", ".join(repr(float(v)) for v in np.ravel(c["t"])) + ",]",
                  "fisheye = false", ""]
    lines += ["[metadata]", 'adjusted = false', f"error = {float((meta or {}).get('error', 0.0))}", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def scale_intrinsics(cam, w, h):
    """标定分辨率与实时分辨率不同时缩放内参"""
    if not cam.get("size"):
        return cam
    sw, sh = float(cam["size"][0]), float(cam["size"][1])
    if abs(sw - w) / w < 0.05 and abs(sh - h) / h < 0.05:
        return cam
    s = w / sw
    if abs(h / sh - s) > 0.05:
        print(f"[警告] {cam['name']} 标定宽高比 {sw:.0f}x{sh:.0f} 与画面 {w}x{h} 不一致")
    cam = dict(cam)
    cam["K"] = cam["K"].copy()
    cam["K"][:2] *= s
    return cam


# ================================================================ calibration: checkerboard helpers
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
CB_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK


class Det:
    """一次检测：pts (N,1,2) float32 像素坐标，ids (N,) 对应板上角点编号"""
    __slots__ = ("pts", "ids")

    def __init__(self, pts, ids):
        self.pts, self.ids = pts.astype(np.float32).reshape(-1, 1, 2), np.asarray(ids).ravel().astype(int)

    def sub(self, ids):
        m = {i: k for k, i in enumerate(self.ids)}
        return self.pts[[m[i] for i in ids]]


class Board:
    """标定板。--board 9x6 = 普通棋盘(内角点)；--board charuco:4x3 = ChArUco(方格数 列x行，带方向)"""

    def __init__(self, args, enhanced=True):
        spec = args.board.lower()
        self.enhanced = enhanced
        self.charuco = spec.startswith("charuco")
        cols, rows = map(int, spec.split(":")[-1].split("x"))
        if self.charuco:
            dname = "DICT_" + args.dict.upper().replace("DICT_", "")
            dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dname))
            marker = args.marker or args.square * 0.75
            self.board = cv2.aruco.CharucoBoard((cols, rows), args.square, marker, dic)
            # 检测器列表，按顺序尝试（见 detect()）：
            #   1) 默认参数 + 亚像素 + 二次找回漏检码（近处、正常情况）
            #   2) 激进参数：更多自适应阈值窗口、允许很小的码、更细的码内采样（远处小板子）
            # 激进参数单独用会多出假码，导致整板被拒（实测 7x5 板近处全部检不出），所以只作兜底。
            self.detectors = [cv2.aruco.CharucoDetector(self.board)]
            if enhanced:
                cp = cv2.aruco.CharucoParameters()
                cp.tryRefineMarkers = True
                dp1 = cv2.aruco.DetectorParameters()
                dp1.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                dp1.minMarkerPerimeterRate = 0.01
                dp2 = cv2.aruco.DetectorParameters()
                dp2.adaptiveThreshWinSizeMin, dp2.adaptiveThreshWinSizeMax, dp2.adaptiveThreshWinSizeStep = 3, 53, 4
                dp2.minMarkerPerimeterRate = 0.01
                dp2.perspectiveRemovePixelPerCell = 8
                dp2.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                cp2 = cv2.aruco.CharucoParameters()
                cp2.tryRefineMarkers = True
                cp2.minMarkers = 1  # 只挨着一个码的角点也插值（远处常只检出部分码）
                self.detectors = [cv2.aruco.CharucoDetector(self.board, cp, dp1),
                                  cv2.aruco.CharucoDetector(self.board, cp2, dp2)]
            self.detector = self.detectors[0]
            self.n_corners = (cols - 1) * (rows - 1)
            self.obj = np.asarray(self.board.getChessboardCorners(), np.float32).reshape(-1, 3)
            self.min_corners = 4
            self.desc = f"ChArUco {cols}x{rows} 格（{len(self.obj)} 个角点），格子 {args.square} m，{dname}"
        else:
            self.pattern = (cols, rows)
            self.obj = np.zeros((rows * cols, 3), np.float32)
            self.obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * args.square
            self.min_corners = rows * cols
            self.desc = f"棋盘 {cols}x{rows} 内角点，格子 {args.square} m"

    def detect(self, f):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        if self.charuco:
            cc, ci, n = None, None, 0
            up = None
            # 依次：原图×各检测器，再 2x 上采样×各检测器（远处小板子）；找全角点就停，否则取角点最多的
            for scale in ((1, 2) if self.enhanced else (1,)):
                for det in self.detectors:
                    if scale == 2 and up is None:
                        up = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                    c2, i2, _, _ = det.detectBoard(g if scale == 1 else up)
                    if i2 is not None and len(i2) > n:
                        cc = c2 if scale == 1 else (c2 + 0.5) / 2.0 - 0.5  # resize 的像素中心约定
                        ci, n = i2, len(i2)
                    if n >= self.n_corners:
                        break
                if n >= self.n_corners:
                    break
            if n < self.min_corners:
                return None
            return Det(cc, ci)
        s = min(1.0, 640 / g.shape[1])
        small = cv2.resize(g, None, fx=s, fy=s) if s < 1 else g
        ok, c = cv2.findChessboardCorners(small, self.pattern, CB_FLAGS)
        if not ok:
            return None
        c = cv2.cornerSubPix(g, (c / s).astype(np.float32), (11, 11), (-1, -1), CRIT)
        return Det(c, np.arange(len(c)))

    def objp(self, det_or_ids):
        ids = det_or_ids.ids if isinstance(det_or_ids, Det) else det_or_ids
        return self.obj[ids]

    def draw(self, v, det, scale):
        if det is None:
            return
        for (x, y), i in zip(det.pts.reshape(-1, 2) * scale, det.ids):
            cv2.circle(v, (int(x), int(y)), 5, (0, 255, 0), -1, cv2.LINE_AA)
            if self.charuco:
                cv2.putText(v, str(i), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        hull = cv2.convexHull((det.pts.reshape(-1, 2) * scale).astype(np.int32))
        cv2.polylines(v, [hull], True, (0, 255, 0), 2)


def board_pose_key(c, w, h):
    """用板的中心、大小、倾斜描述姿态，用来判断是否是"新"视角"""
    p = (c.pts if isinstance(c, Det) else c).reshape(-1, 2)
    ctr = p.mean(0) / [w, h]
    size = np.sqrt(cv2.contourArea(cv2.convexHull(p))) / w
    d = p[-1] - p[0]
    return np.array([ctr[0], ctr[1], size * 2, np.arctan2(d[1], d[0]) / np.pi])


def coverage_img(w, h, corners_list, scale):
    """覆盖率小图：已采集的角点分布"""
    cov = np.zeros((int(h * scale), int(w * scale), 3), np.uint8)
    for c in corners_list:
        hull = cv2.convexHull((c.pts.reshape(-1, 2) * scale).astype(np.int32))
        cv2.fillConvexPoly(cov, hull, (0, 90, 0))
    return cov


def intrinsics_path(args, name):
    return Path(args.intri_dir) / f"intrinsic_{name}.toml"


def save_intrinsic(path, name, Kmat, dist, size, err, n):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        f'name = "{name}"\nsize = [ {size[0]}, {size[1]},]\n'
        "matrix = [ " + ", ".join("[ " + ", ".join(repr(float(v)) for v in row) + ",]" for row in Kmat) + ",]\n"
        "distortions = [ " + ", ".join(repr(float(v)) for v in _dist_out(dist)) + ",]\n"
        f"rms_px = {float(err)}\nn_views = {n}\ncreated = \"{time.strftime('%Y-%m-%d %H:%M:%S')}\"\n",
        encoding="utf-8")


def load_intrinsic(path):
    import toml
    d = toml.load(path)
    return dict(name=d["name"], K=np.array(d["matrix"], float), dist=np.array(d["distortions"], float),
                size=tuple(d["size"]), rms=d.get("rms_px"))


# ================================================================ step 1: intrinsic (one camera at a time)
def cmd_intrinsic(args):
    board = Board(args)
    if args.from_images:
        return intrinsic_from_images(args, board)
    name = args.name or f"cam{args.cam}"
    img_dir = Path(args.intri_dir) / "images" / name
    if img_dir.exists() and any(img_dir.iterdir()):
        old = img_dir.with_name(f"{name}_{time.strftime('%Y%m%d_%H%M%S')}")
        img_dir.rename(old)
        print(f"  旧的内参图已移到 {old}")
    img_dir.mkdir(parents=True, exist_ok=True)
    src = FrameSource([parse_src(args.cam)], args.width, args.height, args.fps, args.backend)
    (w, h, _), = src.info()
    print(f"[内参] {name}: {w}x{h}；{board.desc}")
    print("  把棋盘在画面各处（含四角、边缘）、不同距离和倾角下移动；绿色区域=已覆盖。空格=手动采集，c=计算，q=退出")
    views, keys, last_t = [], [], 0
    result = None
    while True:
        r = src.read()
        if r is None:
            break
        (f,), _ = r
        c = board.detect(f)
        key = cv2.waitKey(1) & 0xFF if not args.no_show else 0
        now = time.time()
        if c is not None and not good_intrinsic_view(board, c):
            c = None  # 角点太少或几乎共线：标定会崩溃或不稳定，不采
        if c is not None:
            k = board_pose_key(c, w, h)
            novel = not keys or min(np.linalg.norm(k - kk) for kk in keys) > args.novelty
            if key == ord(" ") or (novel and now - last_t > args.interval):
                views.append(c)
                keys.append(k)
                last_t = now
                fn = img_dir / f"{len(views):03d}.png"
                cv2.imwrite(str(fn), f)  # 保存原始帧（无损），之后可用 --from-images 重算
                print(f"  采集 {len(views)}/{args.n} -> {fn.name}")
        # 每 10 张做一次快速标定，实时显示误差
        if len(views) >= 8 and len(views) % 5 == 0 and (result is None or result[0] != len(views)):
            try:
                e, Km, dm, _, _ = cv2.calibrateCamera([board.objp(d) for d in views], [d.pts for d in views],
                                                      (w, h), None, None)
                result = (len(views), e, Km, dm)
            except cv2.error:
                result = None  # 预览算不出不影响采集
        if not args.no_show:
            s = 960 / w
            v = cv2.resize(f, None, fx=s, fy=s)
            cov = coverage_img(w, h, views, s)
            v = cv2.addWeighted(v, 1.0, cov, 0.8, 0)
            board.draw(v, c, s)
            txt = f"{name}  views {len(views)}/{args.n}"
            if result:
                txt += f"  RMS {result[1]:.2f}px  fx {result[2][0, 0]:.0f}"
            cv2.putText(v, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(f"intrinsic {name}", v)
        if key == ord("q"):
            src.close()
            cv2.destroyAllWindows()
            return
        if key == ord("c") or len(views) >= args.n:
            break
    src.close()
    cv2.destroyAllWindows()
    print(f"  内参图已保存在 {img_dir}（{len(views)} 张）")
    finish_intrinsic(args, name, views, board, w, h)


def intrinsic_from_images(args, board):
    d = Path(args.from_images)
    files = sorted([f for f in d.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")])
    name = args.name or d.name
    views, size = [], None
    for f in files:
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        size = (img.shape[1], img.shape[0])
        c = board.detect(img)
        print(f"  {f.name}: {'OK' if c is not None else '未检测到棋盘'}")
        if c is not None:
            views.append(c)
    if size is None:
        print(f"{d} 里没有图片")
        return
    finish_intrinsic(args, name, views, board, *size)


def good_intrinsic_view(board, det):
    """内参用的视图：角点够多且不共线（ChArUco 只识别到一两排角点时单应性初始化会失败）"""
    n_total = len(board.obj)
    if len(det.ids) < min(8, n_total):
        return False
    o = board.objp(det)[:, :2]
    sv = np.linalg.svd(o - o.mean(0), compute_uv=False)
    return sv[1] > 0.15 * sv[0]


# webcam 像素是方的：固定 fx=fy，少一个自由度，视图不理想时稳定得多（实测 COCONUTS 的广角相机不固定时 fx 在 600–2100 间乱跳）
DIST_MODELS = {"k4": cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_ASPECT_RATIO,
               "k5": cv2.CALIB_FIX_ASPECT_RATIO,
               "rational": cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO}


def _calib_trimmed(board, views, w, h, flags):
    """标定 → 剔除误差最大的 10% → 再标定"""
    O = [board.objp(d) for d in views]
    P = [d.pts for d in views]
    e, Km, dm, rv, tv = cv2.calibrateCamera(O, P, (w, h), None, None, flags=flags)
    per = []
    for i, (r_, t_) in enumerate(zip(rv, tv)):
        p, _ = cv2.projectPoints(O[i], r_, t_, Km, dm)
        per.append(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - P[i].reshape(-1, 2)) ** 2, 1))))
    keep = sorted(np.argsort(per)[: max(8, int(len(views) * 0.9))])
    e, Km, dm, _, _ = cv2.calibrateCamera([O[i] for i in keep], [P[i] for i in keep], (w, h), None, None,
                                          flags=flags)
    return e, Km, dm, len(keep)


def _cv_error(board, views, w, h, flags, k=5):
    """k 折交叉验证：用其余视图标定，在留出视图上 solvePnP 后的重投影误差均值（看泛化，防过拟合）"""
    idx = np.arange(len(views))
    errs, fxs = [], []
    for s_ in range(k):
        test = idx[s_::k]
        train = np.setdiff1d(idx, test)
        try:
            _, Km, dm, _, _ = cv2.calibrateCamera([board.objp(views[i]) for i in train],
                                                  [views[i].pts for i in train], (w, h), None, None, flags=flags)
        except cv2.error:
            return np.inf, np.inf
        fxs.append(Km[0, 0])
        for i in test:
            o, p = board.objp(views[i]), views[i].pts
            ok, rv, tv = cv2.solvePnP(o, p, Km, dm)
            q, _ = cv2.projectPoints(o, rv, tv, Km, dm)
            errs.append(np.sqrt(np.mean(np.sum((q.reshape(-1, 2) - p.reshape(-1, 2)) ** 2, 1))))
    return float(np.mean(errs)), float(np.std(fxs) / np.mean(fxs))  # 误差, 各折 fx 的相对离散度


def finish_intrinsic(args, name, views, board, w, h):
    n0 = len(views)
    views = [v for v in views if good_intrinsic_view(board, v)]
    if len(views) < n0:
        print(f"  去掉 {n0 - len(views)} 张角点太少/共线的图")
    if len(views) < 8:
        print("可用图太少（<8 张），无法标定")
        return
    model = getattr(args, "dist_model", "auto")
    cands = ("k4", "k5") if model == "auto" else (model,)
    cv = {m: _cv_error(board, views, w, h, DIST_MODELS[m]) for m in cands}
    if model == "auto":
        # 普通镜头 k4 足够；广角镜头加 k3（k5）交叉验证误差明显更小时才用（防过拟合）。
        # rational 在视图不够好时系数会发散（实测出现 k1=1e5），只在手动 --dist-model rational 时用
        model = "k5" if cv["k5"][0] < 0.85 * cv["k4"][0] else "k4"
    print("  交叉验证（留出视图重投影误差 / 各折 fx 离散度）: "
          + "  ".join(f"{m} {v[0]:.3f}px / {v[1] * 100:.1f}%" for m, v in cv.items()) + f"  → 用 {model}")
    e, Km, dm, n = _calib_trimmed(board, views, w, h, DIST_MODELS[model])
    spread = cv[model][1]
    if spread > 0.03:
        print(f"  [警告] 换一部分图焦距就变化 {spread * 100:.0f}%：图的多样性不够，结果不可靠，建议重拍"
              "（整块板子入画、近一些让板子占画面 1/4 以上、多倾斜 30–45°、覆盖四角和边缘）")
    out = intrinsics_path(args, name)
    save_intrinsic(out, name, Km, dm, (w, h), e, n)
    with open(out, "a", encoding="utf-8") as f:
        f.write(f'dist_model = "{model}"\ncv_err_px = {cv[model][0]:.4f}\nfx_spread = {spread:.4f}\n')
    print(f"内参 RMS {e:.3f}px（<0.5 很好，>1 建议重做）  模型 {model}  fx={Km[0, 0]:.1f} fy={Km[1, 1]:.1f} "
          f"cx={Km[0, 2]:.1f} cy={Km[1, 2]:.1f}\n已保存 {out}")


# ================================================================ step 2: extrinsic (N cameras, intrinsics fixed)
def cmd_extrinsic(args):
    board = Board(args)
    srcs = [parse_src(s) for s in args.cams]
    names = args.names or [f"cam{s}" for s in args.cams]
    N = len(srcs)
    intr = []
    for n in names:
        p = intrinsics_path(args, n)
        if not p.exists():
            raise SystemExit(f"缺少 {p}，请先运行: intrinsic --cam <索引> --name {n}")
        intr.append(load_intrinsic(p))
    if args.from_images:
        samples, info = extrinsic_samples_from_images(args.from_images, board, names)
        for i, (w, h, _) in enumerate(info):
            intr[i] = scale_intrinsics(intr[i], w, h)
        return solve_extrinsic(args, board, names, intr, info, samples)
    # 每个样本的原始画面都存下来：内参更新后可以用 --from-images 重算外参，不用重拍
    img_dir = Path(args.intri_dir) / "images" / ("extrinsic_" + "_".join(names))
    if img_dir.exists() and any(img_dir.iterdir()):
        old = img_dir.with_name(f"{img_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}")
        img_dir.rename(old)
        print(f"  旧的外参图已移到 {old}")
    img_dir.mkdir(parents=True, exist_ok=True)
    src = FrameSource(srcs, args.width, args.height, args.fps, args.backend)
    info = src.info()
    for i, (w, h, _) in enumerate(info):
        intr[i] = scale_intrinsics(intr[i], w, h)
    print(f"[外参] {N} 台相机 {names}，参考坐标系 = {names[0]}；{board.desc}")
    print("  拿棋盘让相邻相机同时看到（绿框），自动采集；空格=手动，c=计算，q=退出")
    samples = []  # list[dict cam_idx -> corners]
    pair_cnt = np.zeros((N, N), int)
    last_t, last_key = 0, None
    while True:
        r = src.read()
        if r is None:
            break
        frames, _ = r
        dets = {i: c for i, c in enumerate(board.detect(f) for f in frames) if c is not None}
        key = cv2.waitKey(1) & 0xFF if not args.no_show else 0
        now = time.time()
        if len(dets) >= 2:
            i0 = min(dets)
            k = board_pose_key(dets[i0], *info[i0][:2]) + i0
            novel = last_key is None or np.linalg.norm(k - last_key) > args.novelty
            if key == ord(" ") or (novel and now - last_t > args.interval):
                samples.append(dets)
                for i_, f_ in enumerate(frames):
                    cv2.imwrite(str(img_dir / f"{len(samples):03d}_{names[i_]}.png"), f_)
                for a in dets:
                    for b in dets:
                        if a != b and len(np.intersect1d(dets[a].ids, dets[b].ids)) >= board.min_corners:
                            pair_cnt[a, b] += 1
                last_t, last_key = now, k
                print(f"  样本 {len(samples)}：相机 {[names[i] for i in dets]}")
        connected = _connected(pair_cnt >= args.n)
        if not args.no_show:
            tiles = []
            for i, f in enumerate(frames):
                v = cv2.resize(f, (480, int(480 * f.shape[0] / f.shape[1])))
                board.draw(v, dets.get(i), 480 / f.shape[1])
                n_i = pair_cnt[i].max() if N > 1 else 0
                col = (0, 255, 0) if i in connected else (0, 200, 255)
                cv2.putText(v, f"{names[i]} pairs {n_i}/{args.n}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
                tiles.append(v)
            cols_ = min(N, 3)
            while len(tiles) % cols_:
                tiles.append(np.zeros_like(tiles[0]))
            grid = np.vstack([np.hstack(tiles[i:i + cols_]) for i in range(0, len(tiles), cols_)])
            cv2.imshow("extrinsic", grid)
        if key == ord("q"):
            src.close()
            cv2.destroyAllWindows()
            return
        if key == ord("c") or len(connected) == N:
            break
    src.close()
    cv2.destroyAllWindows()
    print(f"  外参图已保存在 {img_dir}（{len(samples)} 组）")
    solve_extrinsic(args, board, names, intr, info, samples)


def extrinsic_samples_from_images(folder, board, names):
    """读 extrinsic 保存的 001_cam1.png、001_cam2.png ... 重建样本"""
    d = Path(folder)
    groups = {}
    for f in sorted(d.glob("*.png")):
        k, _, nm = f.stem.partition("_")
        if nm in names:
            groups.setdefault(k, {})[names.index(nm)] = f
    samples, size = [], {}
    for k, files in sorted(groups.items()):
        dets = {}
        for i, f in files.items():
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            size[i] = (img.shape[1], img.shape[0])
            c = board.detect(img)
            if c is not None:
                dets[i] = c
        print(f"  {k}: 检测到 {[names[i] for i in sorted(dets)]}")
        if len(dets) >= 2:
            samples.append(dets)
    if len(size) < len(names):
        raise SystemExit(f"{d} 里缺少某些相机的图")
    return samples, [(size[i][0], size[i][1], 0) for i in range(len(names))]


def solve_extrinsic(args, board, names, intr, info, samples):
    N = len(names)
    # 两两 stereoCalibrate（固定内参），再从参考相机沿生成树串起来
    pair_T, pair_err = {}, {}
    for a in range(N):
        for b in range(a + 1, N):
            op, ia, ib = [], [], []
            for s_ in samples:
                if a in s_ and b in s_:
                    common = np.intersect1d(s_[a].ids, s_[b].ids)
                    if len(common) >= board.min_corners:
                        op.append(board.objp(common))
                        ia.append(s_[a].sub(common))
                        ib.append(s_[b].sub(common))
            idx = op
            if len(idx) < 5:
                continue
            e, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
                op, ia, ib, intr[a]["K"], intr[a]["dist"], intr[b]["K"], intr[b]["dist"],
                tuple(info[a][:2]),
                flags=cv2.CALIB_FIX_INTRINSIC | (cv2.CALIB_RATIONAL_MODEL if max(
                    len(np.ravel(intr[a]["dist"])), len(np.ravel(intr[b]["dist"]))) > 5 else 0),
                criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
            pair_T[(a, b)] = (R, T.reshape(3, 1))
            pair_err[(a, b)] = e
            print(f"  {names[a]}-{names[b]}: {len(idx)} 对, 重投影 {e:.3f}px, 距离 {np.linalg.norm(T) * 100:.1f} cm")
    # BFS：world = cam0；x_b = R_ab x_a + T_ab
    pose = {0: (np.eye(3), np.zeros((3, 1)))}
    frontier = [0]
    while frontier:
        a = frontier.pop(0)
        for (p, q), (R, T) in sorted(pair_T.items(), key=lambda kv: pair_err[kv[0]]):
            if p == a and q not in pose:
                Ra, Ta = pose[a]
                pose[q] = (R @ Ra, R @ Ta + T)
                frontier.append(q)
            elif q == a and p not in pose:
                Rinv, Tinv = R.T, -R.T @ T
                Ra, Ta = pose[a]
                pose[p] = (Rinv @ Ra, Rinv @ Ta + Tinv)
                frontier.append(p)
    missing = [names[i] for i in range(N) if i not in pose]
    if missing:
        print(f"[失败] 这些相机和 {names[0]} 没有足够共同样本: {missing}")
        return
    cams = [dict(name=names[i], K=intr[i]["K"], dist=intr[i]["dist"], R=pose[i][0], t=pose[i][1],
                 size=info[i][:2]) for i in range(N)]
    if len(samples) and args.refine:
        cams = bundle_refine(cams, samples, board)
    save_calib(args.out, cams, {"error": float(np.mean(list(pair_err.values())))})
    print(f"已保存 {args.out}（坐标系 = {names[0]}：x 右, y 下, z 前；单位 m）")


def _connected(adj):
    seen, st = {0}, [0]
    while st:
        a = st.pop()
        for b in np.nonzero(adj[a])[0]:
            if b not in seen:
                seen.add(int(b))
                st.append(int(b))
    return seen


def bundle_refine(cams, samples, board):
    """固定内参，联合优化所有相机外参 + 每个样本的板位姿（3 台以上相机时有用）"""
    from scipy.optimize import least_squares
    N = len(cams)
    # 初始化每个样本的板位姿：用看到它的第一台相机 solvePnP，再转到世界系
    boards = []
    for s in samples:
        i = min(s)
        ok, rv, tv = cv2.solvePnP(board.objp(s[i]), s[i].pts, cams[i]["K"], cams[i]["dist"])
        Rb = cams[i]["R"].T @ cv2.Rodrigues(rv)[0]
        tb = cams[i]["R"].T @ (tv - cams[i]["t"])
        boards.append(np.r_[cv2.Rodrigues(Rb)[0].ravel(), tb.ravel()])
    x0 = np.concatenate([np.r_[cv2.Rodrigues(c["R"])[0].ravel(), c["t"].ravel()] for c in cams[1:]] + boards)

    def resid(x):
        ext = [np.zeros(6)] + [x[6 * k:6 * k + 6] for k in range(N - 1)]
        off = 6 * (N - 1)
        out = []
        for j, s in enumerate(samples):
            bj = x[off + 6 * j: off + 6 * j + 6]
            Rb = cv2.Rodrigues(bj[:3])[0]
            for i, c in s.items():
                Pw = board.objp(c) @ Rb.T + bj[3:]
                p, _ = cv2.projectPoints(Pw, ext[i][:3], ext[i][3:], cams[i]["K"], cams[i]["dist"])
                out.append((p.reshape(-1, 2) - c.pts.reshape(-1, 2)).ravel())
        return np.concatenate(out)

    r0 = resid(x0)
    sol = least_squares(resid, x0, loss="huber", f_scale=2.0, max_nfev=200)
    print(f"  联合优化: RMS {np.sqrt(np.mean(r0 ** 2)):.3f} -> {np.sqrt(np.mean(sol.fun ** 2)):.3f} px")
    out = [cams[0]]
    for k in range(N - 1):
        e = sol.x[6 * k:6 * k + 6]
        c = dict(cams[k + 1])
        c["R"] = cv2.Rodrigues(e[:3])[0]
        c["t"] = e[3:].reshape(3, 1)
        out.append(c)
    return out


# ================================================================ pose 2D
def make_models(mode, device, model_dir):
    from rtmlib import YOLOX, RTMPose
    det_f, det_in, pose_f, pose_in = MODELS[mode]
    dev = "cpu" if device == "dml" else device
    det = YOLOX(str(Path(model_dir) / det_f), model_input_size=det_in, backend="onnxruntime", device=dev)
    pose = RTMPose(str(Path(model_dir) / pose_f), model_input_size=pose_in, backend="onnxruntime", device=dev)
    if device == "dml":
        import onnxruntime as ort
        prov = ["DmlExecutionProvider", "CPUExecutionProvider"]
        so = ort.SessionOptions()  # DirectML 要求：关闭 mem pattern、顺序执行
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        det.session = _LockedSession(ort.InferenceSession(str(Path(model_dir) / det_f), so, providers=prov))
        pose.session = _LockedSession(ort.InferenceSession(str(Path(model_dir) / pose_f), so, providers=prov))
    return det, pose


_DML_LOCK = threading.Lock()


class _LockedSession:
    """DirectML 下多个线程同时 Run 会死锁/崩溃（实测两路 PoseWorker 卡死），所以全局串行。
    GPU 上单次推理只有几 ms，串行后两路仍远超 30 fps。"""

    def __init__(self, sess):
        self._s = sess

    def run(self, *a, **kw):
        with _DML_LOCK:
            return self._s.run(*a, **kw)

    def __getattr__(self, name):
        return getattr(self._s, name)


class PoseWorker(threading.Thread):
    """每路相机一个线程（onnxruntime 推理时释放 GIL，两路可并行）"""

    def __init__(self, idx, mode, device, model_dir, det_every):
        super().__init__(daemon=True)
        self.idx = idx
        self.det, self.pose = make_models(mode, device, model_dir)
        self.det_every = det_every
        self.inq, self.outq = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
        self.bbox, self.n = None, 0
        self.t_det, self.t_pose = 0.0, 0.0

    def run(self):
        while True:
            f = self.inq.get()
            if f is None:
                return
            self.outq.put(self.process(f))

    def process(self, f):
        h, w = f.shape[:2]
        if self.bbox is None or self.n % self.det_every == 0:
            t = time.perf_counter()
            boxes = self.det(f)
            self.t_det = time.perf_counter() - t
            if len(boxes):
                boxes = np.asarray(boxes)
                area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                if self.bbox is not None:  # 优先选和上一帧重叠的人
                    cx = (boxes[:, 0] + boxes[:, 2]) / 2
                    pcx = (self.bbox[0] + self.bbox[2]) / 2
                    area = area / (1 + np.abs(cx - pcx) / w * 4)
                self.bbox = boxes[int(np.argmax(area))].tolist()
            elif self.n % self.det_every == 0:
                self.bbox = None
        self.n += 1
        if self.bbox is None:
            return None, None
        t = time.perf_counter()
        kps, scores = self.pose(f, bboxes=[self.bbox])
        self.t_pose = time.perf_counter() - t
        kp, sc = kps[0], scores[0]
        # 用关键点更新跟踪框
        good = sc > 0.3
        if good.sum() >= 5:
            x0, y0 = kp[good].min(0)
            x1, y1 = kp[good].max(0)
            mx, my = (x1 - x0) * 0.15 + 10, (y1 - y0) * 0.12 + 10
            self.bbox = [max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)]
        else:
            self.bbox = None
        return kp, sc


# ================================================================ 3D
def triangulate(cams, pts2d, scores, thr):
    """多视角加权 DLT。pts2d: list[(J,2)]，scores: list[(J,)]。返回 (J,3)、有效 mask、重投影误差(px)"""
    J = pts2d[0].shape[0]
    norm = []
    for c, p in zip(cams, pts2d):
        u = cv2.undistortPoints(p.reshape(-1, 1, 2).astype(np.float64), c["K"], c["dist"]).reshape(-1, 2)
        norm.append(u)
    Ps = [np.hstack([c["R"], c["t"]]) for c in cams]
    X = np.full((J, 3), np.nan)
    err = np.full(J, np.nan)
    for j in range(J):
        rows = []
        for v, P in enumerate(Ps):
            s = scores[v][j]
            if s < thr:
                continue
            x, y = norm[v][j]
            rows.append(s * (x * P[2] - P[0]))
            rows.append(s * (y * P[2] - P[1]))
        if len(rows) < 4:
            continue
        _, _, Vt = np.linalg.svd(np.asarray(rows))
        Xh = Vt[-1]
        if abs(Xh[3]) < 1e-12:
            continue
        X[j] = Xh[:3] / Xh[3]
    ok = ~np.isnan(X[:, 0])
    # 深度为正 + 重投影误差
    errs = []
    for v, c in enumerate(cams):
        Xc = (c["R"] @ X[ok].T + c["t"]).T
        bad = Xc[:, 2] <= 0
        proj, _ = cv2.projectPoints(X[ok], cv2.Rodrigues(c["R"])[0], c["t"], c["K"], c["dist"])
        e = np.linalg.norm(proj.reshape(-1, 2) - pts2d[v][ok], axis=1)
        e[bad] = 1e6
        errs.append(e)
    if ok.any():
        e = np.max(errs, axis=0)
        err[ok] = e
    return X, ok, err


class OneEuro:
    def __init__(self, min_cutoff=1.5, beta=0.3, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x, self.dx, self.t = None, None, None

    @staticmethod
    def _a(cut, dt):
        r = 2 * np.pi * cut * dt
        return r / (r + 1)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        valid = ~np.isnan(x)
        prev = np.where(np.isnan(self.x), x, self.x)
        dx = np.where(valid, (x - prev) / dt, 0)
        ad = self._a(self.dc, dt)
        self.dx = ad * dx + (1 - ad) * np.nan_to_num(self.dx)
        cut = self.mc + self.beta * np.abs(self.dx)
        a = self._a(cut, dt)
        out = np.where(valid, a * x + (1 - a) * prev, np.nan)
        self.x = np.where(valid, out, self.x)
        return out


def angle(a, b, c):
    """b 处夹角（度）"""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if not np.isfinite(n) or n < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


def joint_angles(X):
    g = lambda n: X[K[n]]
    out = {}
    for s in "LR":
        out[f"{s} knee"] = 180 - angle(g(f"{s}Hip"), g(f"{s}Knee"), g(f"{s}Ankle"))
        out[f"{s} hip"] = 180 - angle(g("Neck"), g(f"{s}Hip"), g(f"{s}Knee"))
        out[f"{s} elbow"] = 180 - angle(g(f"{s}Shoulder"), g(f"{s}Elbow"), g(f"{s}Wrist"))
        out[f"{s} ankle"] = angle(g(f"{s}Knee"), g(f"{s}Ankle"), g(f"{s}BigToe")) - 90
    return out


# ================================================================ head pose 3D
# 头部坐标系（列向量，世界坐标 = Calib.toml 的世界系，自己标定时即 cam1 坐标系）：
#   f = 前（鼻子方向）, l = 左, u = 上   →  R_head = [f l u]，右手系（f × l = u）
# 角度 = R_ref^T · R_head 按 ZYX 分解：
#   yaw   绕上轴，+ = 向左转头
#   pitch 绕左右轴，+ = 抬头
#   roll  绕前轴，+ = 头向右肩歪
# R_ref 默认为“正对 cam1、头正直”（前 = 指向 cam1 的水平方向，上 = 世界上方向）；按 z 后为当时的头部姿态。
HEAD_IDX = dict(nose=0, leye=1, reye=2, lear=3, rear=4, top=17, neck=18)
# 标准定义（brief）：左右轴 = 右耳 − 左耳，上轴 = 头顶 − 双耳中点，中心 = 双耳中点。
# 缺点时的退化组合（左右轴用双眼 / 上轴用 双耳(双眼)中点 − 颈）与标准定义差一个固定旋转（例如用双眼时上轴向后倾 ~30°），
# 直接切换会让角度跳几十度。所以对每种退化组合保存一个“到标准坐标系”的偏移：
# 默认值由一个平均头部模型算出，运行中只要标准组合和退化组合同时可用，就在线更新为这个人的真实偏移。
HEAD_COMBOS = [("ears", "top"), ("ears", "neck"), ("eyes", "top"), ("eyes", "neck")]
# 平均头部模型（米）：x 前, y 左, z 上，原点 = 双耳中点（只用于退化组合的默认偏移）
HEAD_MODEL = {0: [0.10, 0.0, -0.01], 1: [0.085, 0.032, 0.025], 2: [0.085, -0.032, 0.025],
              3: [0.0, 0.075, 0.0], 4: [0.0, -0.075, 0.0], 17: [0.0, 0.0, 0.13], 18: [-0.03, 0.0, -0.15]}


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if np.isfinite(n) and n > 1e-9 else None


def _combo_frame(p, ok, lr, ud):
    """某一种 (左右轴来源, 上轴来源) 组合的原始坐标系 → (R=[前 左 上], 中心) 或 None"""
    if lr == "ears":
        if not (ok["lear"] and ok["rear"]) or not 0.06 < np.linalg.norm(p["rear"] - p["lear"]) < 0.30:
            return None
        right, mid = p["rear"] - p["lear"], (p["rear"] + p["lear"]) / 2
    else:
        if not (ok["leye"] and ok["reye"]) or not 0.03 < np.linalg.norm(p["reye"] - p["leye"]) < 0.12:
            return None
        right, mid = p["reye"] - p["leye"], (p["reye"] + p["leye"]) / 2
    if ud == "top":
        up = _unit(p["top"] - mid) if ok["top"] else None
    else:
        up = _unit(mid - p["neck"]) if ok["neck"] else None
    r = _unit(right)
    if up is None or r is None or abs(float(r @ up)) > 0.7:  # 上轴与左右轴夹角 < ~45° 视为不可靠
        return None
    f = _unit(np.cross(up, r))  # 右手系：前 = 上 × 右
    if f is None:
        return None
    u = np.cross(r, f)          # 正交化后的上轴
    return np.column_stack([f, -r, u]), mid


_FLIP_LR = np.diag([-1.0, -1.0, 1.0])  # 左右标签互换：右轴取反 → 前、左取反，上不变


def _default_head_offsets():
    X = np.full((26, 3), np.nan)
    for j, v in HEAD_MODEL.items():
        X[j] = v
    p = {k: X[i] for k, i in HEAD_IDX.items()}
    ok = {k: True for k in p}
    Rc, cc = _combo_frame(p, ok, "ears", "top")
    offs = {}
    for cb in HEAD_COMBOS:
        R, c = _combo_frame(p, ok, *cb)
        offs[cb] = (R.T @ Rc, R.T @ (cc - c))  # R_std = R·Roff ;  c_std = c + R·coff
    return offs


DEFAULT_HEAD_OFFSETS = _default_head_offsets()


def head_frame(X, offsets=None):
    """X: (J,3) 三角化后的 HALPE-26（缺失为 NaN）。
    返回 dict(center, R, src, flipped, raw) 或 None（点不够/几何不合理 → 无效）。
    R 的列 = 头部 [前 左 上] 在世界系中的方向；raw = 各可用组合的原始 (R, 中心)，供在线更新偏移。"""
    offsets = offsets or DEFAULT_HEAD_OFFSETS
    p = {k: X[i] for k, i in HEAD_IDX.items()}
    ok = {k: bool(np.isfinite(v).all()) for k, v in p.items()}
    raw = {}
    for cb in HEAD_COMBOS:
        fr = _combo_frame(p, ok, *cb)
        if fr is not None:
            raw[cb] = fr
    if not raw:
        return None
    cb = next(c for c in HEAD_COMBOS if c in raw)  # 按优先级取第一个可用组合
    Rr, cr = raw[cb]
    Roff, coff = offsets[cb]

    def to_std(Rr_):
        return Rr_ @ Roff, cr + Rr_ @ coff

    R, c = to_std(Rr)
    flipped = False
    if ok["nose"] and float((p["nose"] - c) @ R[:, 0]) < 0:
        # 前向与“鼻 − 头部中心”不一致：左右标签多半反了（背身/误检），翻转左右后再试
        R2, c2 = to_std(Rr @ _FLIP_LR)
        if float((p["nose"] - c2) @ R2[:, 0]) > 0:
            R, c, flipped = R2, c2, True
            raw = {k: (v[0] @ _FLIP_LR, v[1]) for k, v in raw.items()}
        else:
            return None
    return dict(center=c, R=R, src="+".join(cb), flipped=flipped, raw=raw)


def world_head_ref(up, cam_forward):
    """“正对相机、头正直”的参考姿态：人的前向 = 指向相机（相机光轴反向）在水平面的投影"""
    u = _unit(np.asarray(up, float))
    f = -np.asarray(cam_forward, float)
    f = _unit(f - u * (f @ u))
    if f is None:  # 相机竖直朝下/朝上时退化
        f = _unit(np.cross(u, [1.0, 0, 0])) if abs(u[0]) < 0.9 else _unit(np.cross(u, [0, 1.0, 0]))
    return np.column_stack([f, np.cross(u, f), u])


def euler_zyx(R):
    """R = Rz(yaw)·Ry(p)·Rx(roll)；返回 (yaw, pitch, roll) 度，pitch 取 −p 使抬头为正"""
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    p = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    return float(yaw), float(-p), float(roll)


def rot_to_quat(R):
    """返回 (w, x, y, z)"""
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
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def quat_to_rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_angle_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


class HeadPoseTracker:
    """每帧：三角化点 → 头部坐标系 → 平滑（四元数 + 中心 One-Euro）→ 相对参考的 yaw/pitch/roll。
    无效帧（点缺失、几何不合理、单帧突跳）输出 valid=False，不更新滤波器状态。"""

    def __init__(self, ref_R, min_cutoff=1.0, beta=0.5, max_jump_deg=45.0):
        self.world_ref = ref_R
        self.ref = ref_R
        self.zeroed = False
        self.f_q = OneEuro(min_cutoff, beta)
        self.f_c = OneEuro(min_cutoff, beta)
        self.q_prev = None
        self.R_last, self.t_last = None, None
        self.max_jump = max_jump_deg
        self.n_reject = 0
        self.last = None
        self.offsets = dict(DEFAULT_HEAD_OFFSETS)
        self.n_learn = {cb: 0 for cb in HEAD_COMBOS}

    def _learn_offsets(self, raw):
        """标准组合与退化组合同时可用时，在线估计这个人的退化组合偏移（EMA）"""
        std = ("ears", "top")
        if std not in raw:
            return
        Rs, cs = raw[std]
        for cb, (Rr, cr) in raw.items():
            if cb == std:
                continue
            Ro, co = Rr.T @ Rs, Rr.T @ (cs - cr)
            n = self.n_learn[cb] = self.n_learn[cb] + 1
            a = max(1.0 / n, 0.02)  # 前几帧接近平均，之后慢速 EMA
            q0, q1 = rot_to_quat(self.offsets[cb][0]), rot_to_quat(Ro)
            if q0 @ q1 < 0:
                q1 = -q1
            q = (1 - a) * q0 + a * q1
            self.offsets[cb] = (quat_to_rot(q / np.linalg.norm(q)), (1 - a) * self.offsets[cb][1] + a * co)

    def zero(self):
        """把当前（平滑后）头部姿态设为 0°"""
        if self.last and self.last["valid"]:
            self.ref = self.last["R"]
            self.zeroed = True
            return True
        return False

    def reset_zero(self):
        self.ref, self.zeroed = self.world_ref, False

    def update(self, X, t):
        out = dict(valid=False, center=np.full(3, np.nan), R=None, quat=np.full(4, np.nan),
                   ypr=(np.nan, np.nan, np.nan), src="", flipped=False)
        hf = head_frame(X, self.offsets) if X is not None else None
        if hf is not None and self.R_last is not None and t - self.t_last < 0.3:
            # 单帧突跳（多半是左右/关键点误检）：拒绝；连续多次则认为是真实运动，重置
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
        if self.q_prev is not None and float(q @ self.q_prev) < 0:  # q 与 −q 同一旋转，保持连续
            q = -q
        qs = self.f_q(q, t)
        cs = self.f_c(hf["center"], t)
        qs = qs / np.linalg.norm(qs)
        self.q_prev = qs
        Rs = quat_to_rot(qs)
        self.R_last, self.t_last = hf["R"], t
        out.update(valid=True, center=cs, R=Rs, quat=qs, ypr=euler_zyx(self.ref.T @ Rs), R_rel=self.ref.T @ Rs,
                   src=hf["src"], flipped=hf["flipped"])
        self.last = out
        return out


HEAD_AXIS_COLORS = [(0, 0, 255), (0, 200, 0), (255, 80, 0)]  # 前=红 左=绿 上=蓝 (BGR)


def draw_head_axes_2d(img, cam, head, length=0.12):
    """把头部三轴投影到某路相机画面"""
    if not head or not head["valid"]:
        return
    c = head["center"]
    pts = np.vstack([c] + [c + head["R"][:, k] * length for k in range(3)])
    Xc = (cam["R"] @ pts.T + cam["t"]).T
    if (Xc[:, 2] <= 0.05).any():
        return
    proj, _ = cv2.projectPoints(pts, cv2.Rodrigues(cam["R"])[0], cam["t"], cam["K"], cam["dist"])
    proj = proj.reshape(-1, 2)
    if not np.isfinite(proj).all() or np.abs(proj).max() > 1e5:
        return
    s = max(1, img.shape[1] // 640)
    o = tuple(int(v) for v in proj[0])
    for k in range(3):
        cv2.arrowedLine(img, o, tuple(int(v) for v in proj[k + 1]), HEAD_AXIS_COLORS[k], 3 * s, cv2.LINE_AA,
                        tipLength=0.2)


# ================================================================ 3D 头像（跟随头部姿态的简易头模型）
class HeadAvatar:
    """头部本地系（x 前, y 左, z 上，原点 = 双耳中点）下的多边形头模型：椭球脸/头发 + 眼、鼻、嘴、耳。
    render() 用画家算法（按深度排序 + 背面剔除）cv2.fillPoly 画到任意正交视图；project_wire() 投影到相机画面。"""
    SKIN, SKIN_DARK, HAIR = (150, 185, 235), (120, 150, 200), (40, 45, 60)
    EYE, NOSE, MOUTH, EAR = (30, 30, 30), (60, 60, 220), (70, 40, 190), (130, 165, 220)

    def __init__(self, depth=0.20, width=0.16, height=0.22, n_lat=12, n_lon=20):
        a, b, c = depth / 2, width / 2, height / 2
        self.abc = np.array([a, b, c])
        off = np.array([0.01, 0.0, 0.02])  # 椭球中心相对双耳中点：略靠前、靠上
        self.off = off
        polys = []  # (顶点 (k,3), 颜色, 法向 or None(双面), 是否画线框)

        def surf(th, ph):  # th: 0(顶)..pi(底)，ph: 0 = 正前方，逆时针向左
            return off + np.array([a * np.sin(th) * np.cos(ph), b * np.sin(th) * np.sin(ph), c * np.cos(th)])

        ths = np.linspace(0, np.pi, n_lat + 1)
        phs = np.linspace(-np.pi, np.pi, n_lon + 1)
        for i in range(n_lat):
            for j in range(n_lon):
                v = np.array([surf(ths[i], phs[j]), surf(ths[i], phs[j + 1]),
                              surf(ths[i + 1], phs[j + 1]), surf(ths[i + 1], phs[j])])
                m = (ths[i] + ths[i + 1]) / 2
                p = (phs[j] + phs[j + 1]) / 2
                cen = v.mean(0) - off
                n = cen / self.abc ** 2
                n /= np.linalg.norm(n)
                front = abs(p) < np.radians(70)
                if m < np.radians(50) or (m < np.radians(100) and abs(p) > np.radians(110)):
                    col = self.HAIR  # 头顶和后脑勺是头发
                elif front:
                    col = self.SKIN
                else:
                    col = self.SKIN_DARK
                polys.append((v, col, n, True))

        def on_face(y, z, out=0.003):  # 正面椭球表面上 (y, z) 处的点
            r = 1 - (y / b) ** 2 - ((z - off[2]) / c) ** 2
            return np.array([off[0] + a * np.sqrt(max(r, 0.05)) + out, y, z])

        def ellipse_on_face(yc, zc, ry, rz, k=10, out=0.003):
            t = np.linspace(0, 2 * np.pi, k, endpoint=False)
            return np.array([on_face(yc + ry * np.cos(q), zc + rz * np.sin(q), out) for q in t])

        fwd = np.array([1.0, 0, 0])
        for sgn in (1, -1):  # 眼睛（白眼 + 黑瞳）
            polys.append((ellipse_on_face(sgn * 0.033, 0.035, 0.016, 0.009, out=0.002), (235, 235, 235), fwd, False))
            polys.append((ellipse_on_face(sgn * 0.033, 0.035, 0.007, 0.007, out=0.004), self.EYE, fwd, False))
            # 眉毛
            polys.append((np.array([on_face(sgn * 0.018, 0.055, 0.003), on_face(sgn * 0.050, 0.058, 0.003),
                                    on_face(sgn * 0.050, 0.052, 0.003), on_face(sgn * 0.018, 0.050, 0.003)]),
                          self.HAIR, fwd, False))
        # 鼻子：底边在脸上，鼻尖向前突出 3 cm
        base_l, base_r, top = on_face(0.016, -0.005, 0), on_face(-0.016, -0.005, 0), on_face(0, 0.03, 0)
        tip = on_face(0, 0.0, 0) + np.array([0.03, 0, 0])
        for tri in ((top, base_l, tip), (top, tip, base_r), (base_l, base_r, tip)):
            tri = np.array(tri)
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n /= np.linalg.norm(n)
            if n @ (tri.mean(0) - off) < 0:
                n = -n
            polys.append((tri, self.NOSE, n, True))
        polys.append((ellipse_on_face(0, -0.045, 0.025, 0.007, k=12, out=0.002), self.MOUTH, fwd, False))
        for sgn in (1, -1):  # 耳朵：两侧竖直的椭圆片，双面
            t = np.linspace(0, 2 * np.pi, 10, endpoint=False)
            ear = np.array([[-0.005 + 0.016 * np.cos(q), sgn * (b + 0.006), 0.005 + 0.028 * np.sin(q)] for q in t])
            polys.append((ear, self.EAR, None, True))
        self.polys = polys
        self.last = None  # 最近一次有效的 (R, center)

    def world_polys(self, R, c):
        return [(c + v @ R.T, col, None if n is None else R @ n, wire) for v, col, n, wire in self.polys]

    @staticmethod
    def render(img, polys, M, t, scale, cx, cy, grey=False, alpha=1.0):
        """正交视图：view = M·p + t，屏幕 = (cx + scale·v0, cy + scale·v1)，v2 = 深度（越大越远）"""
        items = []
        light = np.array([-0.4, -0.6, -0.7])
        light /= np.linalg.norm(light)
        for v, col, n, _ in polys:
            q = v @ M.T + t
            if n is not None:
                nv = M @ n
                if nv[2] > 0.05:  # 背面剔除
                    continue
                shade = 0.55 + 0.45 * max(0.0, float(nv @ light))
            else:
                shade = 0.85
            if grey:
                g = int(np.mean(col) * 0.6)
                col = (g, g, g)
            colr = tuple(int(min(255, ch * shade)) for ch in col)
            pts = np.stack([cx + scale * q[:, 0], cy + scale * q[:, 1]], 1)
            items.append((q[:, 2].mean(), pts, colr))
        items.sort(key=lambda it: -it[0])  # 远的先画
        layer = img.copy() if alpha < 1 else img
        for _, pts, colr in items:
            p = np.round(pts * 4).astype(np.int32)  # 2 位小数精度，fillPoly shift=2
            cv2.fillPoly(layer, [p], colr, cv2.LINE_AA, shift=2)
        if alpha < 1:
            cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)

    def project_wire(self, img, cam, R, c, color=(80, 255, 255)):
        """把头模型线框（只画朝向相机的面）投影到相机画面"""
        Rc, tc = cam["R"], cam["t"].ravel()
        C = -Rc.T @ tc  # 相机中心
        segs = []
        for v, _, n, wire in self.world_polys(R, c):
            if not wire:
                continue
            if n is not None and n @ (v.mean(0) - C) > 0:
                continue
            segs.append(v)
        if not segs:
            return
        allv = np.vstack(segs)
        if ((Rc @ allv.T).T + tc)[:, 2].min() <= 0.05:
            return
        proj, _ = cv2.projectPoints(allv, cv2.Rodrigues(Rc)[0], tc, cam["K"], cam["dist"])
        proj = proj.reshape(-1, 2)
        if not np.isfinite(proj).all() or np.abs(proj).max() > 1e5:
            return
        k = 0
        lines = []
        for v in segs:
            lines.append(np.round(proj[k:k + len(v)] * 4).astype(np.int32))
            k += len(v)
        cv2.polylines(img, lines, True, color, 1, cv2.LINE_AA, shift=2)


# 头像面板的固定视角：从人的正前方稍偏右上方看（不受 3D 视图鼠标旋转影响）
def _panel_view():
    M0 = np.array([[0, 1.0, 0], [0, 0, -1.0], [-1.0, 0, 0]])  # 面对面：屏幕右 = 头的左，屏幕下 = −上，深度 = −前
    yaw, pitch = np.radians(-15), np.radians(10)
    Rz_ = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    Ry_ = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    return M0 @ Rz_ @ Ry_


PANEL_VIEW = _panel_view()


def draw_avatar_panel(img, avatar, head, zeroed, x0, y0, size=200):
    """img 上 (x0, y0) 处画头像面板：只按相对参考的 yaw/pitch/roll 转动"""
    roi = img[y0:y0 + size, x0:x0 + size]
    roi[:] = (roi * 0.25 + np.array([45, 35, 30]) * 0.75).astype(np.uint8)
    valid = head is not None and head["valid"]
    if valid:
        avatar.panel_R = head["R_rel"]
    R = getattr(avatar, "panel_R", None)
    if R is None:
        R = np.eye(3)
    polys = avatar.world_polys(R, -avatar.off * 0)  # 双耳中点放在面板中心
    HeadAvatar.render(roi, polys, PANEL_VIEW, np.zeros(3), size * 2.6, size / 2, size / 2 + 8, grey=not valid)
    cv2.rectangle(img, (x0, y0), (x0 + size - 1, y0 + size - 1), (200, 200, 200), 1)
    lbl = "HEAD (zeroed)" if zeroed else "HEAD (vs cam1)"
    put_text_outlined(img, lbl, (x0 + 6, y0 + 16), 0.45, (230, 230, 230))
    if valid:
        yw, pt, rl = head["ypr"]
        put_text_outlined(img, f"Y{yw:+5.0f} P{pt:+5.0f} R{rl:+5.0f}", (x0 + 6, y0 + size - 8), 0.45, (0, 255, 255))
    else:
        put_text_outlined(img, "no head", (x0 + 6, y0 + size - 8), 0.45, (150, 150, 150))



# ================================================================ 3D viewer (OpenCV)
class Viewer3D:
    def __init__(self, size, up_axis):
        self.size = size
        self.yaw, self.pitch, self.zoom = 30.0, 15.0, 1.0
        self.drag = None
        # up_axis: 世界坐标中"上"的方向向量
        self.up = np.asarray(up_axis, dtype=float)
        self.center = None

    def on_mouse(self, ev, x, y, flags, offset_x):
        x -= offset_x
        if ev == cv2.EVENT_LBUTTONDOWN and x >= 0:
            self.drag = (x, y, self.yaw, self.pitch)
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
            x0, y0, yw, pt = self.drag
            self.yaw = yw + (x - x0) * 0.5
            self.pitch = float(np.clip(pt + (y - y0) * 0.5, -89, 89))
        elif ev == cv2.EVENT_LBUTTONUP:
            self.drag = None
        elif ev == cv2.EVENT_MOUSEWHEEL and x >= 0:
            self.zoom *= 1.1 if flags > 0 else 1 / 1.1

    def _basis(self):
        """把世界坐标转到 z-up 的显示坐标"""
        up = self.up / np.linalg.norm(self.up)
        ref = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
        x = ref - up * ref.dot(up)
        x /= np.linalg.norm(x)
        y = np.cross(up, x)
        return np.stack([x, y, up])  # 行向量

    def render(self, X, cams, floor_z=None, head=None):
        S = self.size
        img = np.full((S, S, 3), 25, np.uint8)
        B = self._basis()
        P = (B @ X.T).T if X is not None else None
        if P is not None and np.isfinite(P).any():
            c = np.nanmean(P[[K["Hip"], K["Neck"], K["LHip"], K["RHip"]]], axis=0)
            if np.isfinite(c).all():
                self.center = c if self.center is None else 0.9 * self.center + 0.1 * c
        if self.center is None:
            self.center = np.zeros(3)
        cy, sy = np.cos(np.radians(self.yaw)), np.sin(np.radians(self.yaw))
        cp, sp = np.cos(np.radians(self.pitch)), np.sin(np.radians(self.pitch))
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        scale = S / 2.6 * self.zoom

        def proj(p):
            q = Rx @ (Rz @ (p - self.center))
            # 视线沿 +y，屏幕 x=q0，屏幕上=q2
            return int(S / 2 + q[0] * scale), int(S / 2 - q[2] * scale), q[1]

        # 地面网格
        if P is not None:
            feet = P[[K[n] for n in ("LHeel", "RHeel", "LBigToe", "RBigToe", "LAnkle", "RAnkle")], 2]
            if np.isfinite(feet).any():
                f = float(np.nanmin(feet))
                self.floor = f if getattr(self, "floor", None) is None else 0.95 * self.floor + 0.05 * f
        fz = getattr(self, "floor", None)
        if fz is None:
            fz = self.center[2] - 0.9
        for v in np.arange(-1.5, 1.51, 0.5):
            for a, b in ((np.array([v, -1.5, 0]), np.array([v, 1.5, 0])), (np.array([-1.5, v, 0]), np.array([1.5, v, 0]))):
                a = a + np.array([self.center[0], self.center[1], fz])
                b = b + np.array([self.center[0], self.center[1], fz])
                p1, p2 = proj(a), proj(b)
                cv2.line(img, p1[:2], p2[:2], (60, 60, 60), 1, cv2.LINE_AA)
        # 相机位置
        for i, cam in enumerate(cams or []):
            C = (B @ (-cam["R"].T @ cam["t"]).ravel())
            p = proj(C)
            if 0 <= p[0] < S and 0 <= p[1] < S:
                cv2.drawMarker(img, p[:2], (200, 200, 0), cv2.MARKER_TRIANGLE_UP, 14, 2)
                cv2.putText(img, f"cam{i}", (p[0] + 6, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 0), 1)
        if P is not None:
            for a, b in BONE_IDX:
                if np.isfinite(P[a]).all() and np.isfinite(P[b]).all():
                    pa, pb = proj(P[a]), proj(P[b])
                    cv2.line(img, pa[:2], pb[:2], kp_color(b), 3, cv2.LINE_AA)
            for j in range(len(P)):
                if np.isfinite(P[j]).all():
                    cv2.circle(img, proj(P[j])[:2], 4, (240, 240, 240), -1, cv2.LINE_AA)
        av = getattr(self, "avatar", None)
        if av is not None and getattr(self, "show_avatar", True):
            if head is not None and head["valid"]:
                av.last = (head["R"], head["center"])
            if av.last is not None:
                Rv = Rx @ Rz
                P2 = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # q → (屏幕x, 屏幕y向下, 深度)
                M = P2 @ Rv @ B
                t = -P2 @ Rv @ self.center
                HeadAvatar.render(img, av.world_polys(*av.last), M, t, scale, S / 2, S / 2,
                                  grey=not (head is not None and head["valid"]), alpha=0.9)
        if head is not None and head["valid"]:
            o = proj(B @ head["center"])
            for k in range(3):
                e = proj(B @ (head["center"] + head["R"][:, k] * 0.15))
                cv2.arrowedLine(img, o[:2], e[:2], HEAD_AXIS_COLORS[k], 2, cv2.LINE_AA, tipLength=0.2)
        cv2.putText(img, "3D (drag=rotate, wheel=zoom)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        return img, B


def draw_2d(img, kp, sc, thr, bbox=None):
    if kp is None:
        return
    s = max(1, img.shape[1] // 640)
    for a, b in BONE_IDX:
        if sc[a] > thr and sc[b] > thr:
            cv2.line(img, tuple(map(int, kp[a])), tuple(map(int, kp[b])), kp_color(b), 2 * s, cv2.LINE_AA)
    for j in range(len(kp)):
        if sc[j] > thr:
            cv2.circle(img, tuple(map(int, kp[j])), 3 * s, (255, 255, 255), -1, cv2.LINE_AA)


# ================================================================ recording
class VideoSaver(threading.Thread):
    """后台写原始视频，避免拖慢主循环"""

    def __init__(self, path, fps, size):
        super().__init__(daemon=True)
        self.q = queue.Queue(maxsize=120)
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.dropped = 0
        self.start()

    def put(self, f):
        try:
            self.q.put_nowait(f)
        except queue.Full:
            self.dropped += 1

    def run(self):
        while True:
            f = self.q.get()
            if f is None:
                break
            self.w.write(f)
        self.w.release()

    def close(self):
        self.q.put(None)
        self.join(timeout=30)


class Recorder:
    """一次录制 = 一个文件夹：
       cam{i}_2d.csv  每路 2D 关键点（像素 x, y, 置信度）
       points3d.csv / points3d.trc  3D 关键点（m，平滑后）
       cam{i}.mp4  原始视频（可选）、Calib.toml 副本、info.txt"""

    def __init__(self, out_dir, n_cams, cam_names, calib_path=None, video_fps=None, video_sizes=None):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = Path(out_dir) / f"session_{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n_cams = n_cams
        self.f2d, self.w2d = [], []
        for i in range(n_cams):
            f = open(self.dir / f"cam{i + 1}_2d.csv", "w", newline="", encoding="utf-8")
            w = csv.writer(f)
            hdr = ["frame", "time_s"]
            for n in KP_NAMES:
                hdr += [f"{n}_x", f"{n}_y", f"{n}_score"]
            w.writerow(hdr)
            self.f2d.append(f)
            self.w2d.append(w)
        self.has3d = calib_path is not None
        if self.has3d:
            self.f3d = open(self.dir / "points3d.csv", "w", newline="", encoding="utf-8")
            self.w3d = csv.writer(self.f3d)
            hdr = ["frame", "time_s"]
            for n in KP_NAMES:
                hdr += [f"{n}_X", f"{n}_Y", f"{n}_Z"]
            self.w3d.writerow(hdr)
            self.fhead = open(self.dir / "head_pose.csv", "w", newline="", encoding="utf-8")
            self.whead = csv.writer(self.fhead)
            self.whead.writerow(["frame", "time_s", "valid", "ref", "cx", "cy", "cz", "yaw_deg", "pitch_deg",
                                 "roll_deg", "qw", "qx", "qy", "qz"]
                                + [f"R{i}{j}" for i in range(3) for j in range(3)])
            import shutil
            shutil.copy(calib_path, self.dir / "Calib.toml")
        self.videos = []
        if video_fps:
            for i, size in enumerate(video_sizes):
                self.videos.append(VideoSaver(self.dir / f"cam{i + 1}.mp4", video_fps, size))
        (self.dir / "info.txt").write_text(
            f"start = {time.strftime('%Y-%m-%d %H:%M:%S')}\ncameras = {cam_names}\nkeypoints = HALPE_26\n"
            "2D: 像素坐标, 置信度<阈值的点仍写出, 未检测到人则为空\n3D: 米, 坐标系同 Calib.toml\n"
            "head_pose.csv: 头部中心(双耳中点, m, 世界系); yaw/pitch/roll(度, 相对参考: cam1=正对 cam1, zeroed=按 z 置零时的姿态;\n"
            "  yaw+ 向左转, pitch+ 抬头, roll+ 向右肩歪); 四元数 wxyz 与 R00..R22 = 头部相对世界系的旋转, 列 = [前 左 上]; valid=0 时为空\n",
            encoding="utf-8")
        self.rows, self.t0, self.n = [], None, 0

    def add(self, t, res, X, frames=None, head=None, head_zeroed=False):
        if self.t0 is None:
            self.t0 = t
        tt = round(t - self.t0, 4)
        if self.has3d:
            r = lambda v, k=5: "" if not np.isfinite(v) else round(float(v), k)
            if head is not None and head["valid"]:
                c, q, ypr = head["center"], head["quat"], head["ypr"]
                Rm = head["R"].ravel()
            else:
                c, q, ypr, Rm = [np.nan] * 3, [np.nan] * 4, [np.nan] * 3, [np.nan] * 9
            self.whead.writerow([self.n, tt, int(bool(head and head["valid"])), "zeroed" if head_zeroed else "cam1"]
                                + [r(v) for v in c] + [r(v, 2) for v in ypr] + [r(v, 6) for v in q]
                                + [r(v, 6) for v in Rm])
        for (kp, sc), w in zip(res, self.w2d):
            if kp is None:
                w.writerow([self.n, tt] + [""] * (3 * len(KP_NAMES)))
            else:
                vals = np.column_stack([kp, sc]).ravel()
                w.writerow([self.n, tt] + [round(float(v), 3) for v in vals])
        if self.has3d:
            Xw = X if X is not None else np.full((len(KP_NAMES), 3), np.nan)
            self.w3d.writerow([self.n, tt] + [("" if not np.isfinite(v) else round(float(v), 5)) for v in Xw.ravel()])
            self.rows.append((t - self.t0, Xw.copy()))
        if frames is not None:
            for vs, f in zip(self.videos, frames):
                vs.put(f)
        self.n += 1

    def close(self):
        for f in self.f2d:
            f.close()
        for v in self.videos:
            v.close()
        dropped = sum(v.dropped for v in self.videos)
        if self.has3d:
            self.f3d.close()
            self.fhead.close()
            if len(self.rows) > 1:
                ts = np.array([r[0] for r in self.rows])
                rate = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)
                trc = self.dir / "points3d.trc"
                with open(trc, "w", encoding="utf-8") as f:
                    f.write(f"PathFileType\t4\t(X/Y/Z)\t{trc.name}\n")
                    f.write("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n")
                    f.write(f"{rate:.2f}\t{rate:.2f}\t{len(ts)}\t{len(KP_NAMES)}\tm\t{rate:.2f}\t1\t{len(ts)}\n")
                    f.write("Frame#\tTime\t" + "\t\t\t".join(KP_NAMES) + "\n")
                    f.write("\t\t" + "\t".join(f"X{i + 1}\tY{i + 1}\tZ{i + 1}" for i in range(len(KP_NAMES))) + "\n\n")
                    for i, (t, X) in enumerate(self.rows):
                        vals = "\t".join("" if not np.isfinite(v) else f"{v:.5f}" for v in X.ravel())
                        f.write(f"{i + 1}\t{t:.4f}\t{vals}\n")
        with open(self.dir / "info.txt", "a", encoding="utf-8") as f:
            f.write(f"end = {time.strftime('%Y-%m-%d %H:%M:%S')}\nframes = {self.n}\n")
            if dropped:
                f.write(f"video_dropped_frames = {dropped}\n")
        return self.dir


BTN = dict(w=170, h=46, margin=12)


def put_text_outlined(img, text, org, scale, color):
    """黑边文字。不用“粗黑字 + 细彩字”叠加：OpenCV 5 的字宽随线宽变化，两层会错位重影"""
    x, y = org
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def button_rect(canvas_w, panel):
    x1 = canvas_w - panel - BTN["margin"]
    return (x1 - BTN["w"], BTN["margin"], x1, BTN["margin"] + BTN["h"])


def draw_button(canvas, rect, recording, n, secs):
    x0, y0, x1, y1 = rect
    col = (40, 40, 200) if recording else (40, 160, 40)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), col, -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 255, 255), 2)
    label = "STOP" if recording else "START"
    cv2.circle(canvas, (x0 + 22, (y0 + y1) // 2), 9, (255, 255, 255), -1 if not recording else 2)
    cv2.putText(canvas, label, (x0 + 40, y1 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    if recording:
        put_text_outlined(canvas, f"REC {secs:5.1f}s  {n} frames", (x0 - 10, y1 + 24), 0.6, (60, 60, 255))


# ================================================================ run
def cmd_run(args):
    srcs = [parse_src(s) for s in args.cams]
    src = FrameSource(srcs, args.width, args.height, args.fps, args.backend, args.video_step)
    info = src.info()
    for i, (w, h, f) in enumerate(info):
        print(f"cam{i}: {srcs[i]}  {w}x{h} @ {f:.1f}")

    cams = None
    if args.calib and Path(args.calib).exists():
        cams = load_calib(args.calib, args.calib_cams)
        if len(cams) < len(srcs):
            raise SystemExit(f"标定文件里只有 {len(cams)} 个相机")
        cams = [scale_intrinsics(c, w, h) for c, (w, h, _) in zip(cams[:len(srcs)], info)]
        Cs = [(-c["R"].T @ c["t"]).ravel() for c in cams]
        print("基线: %.2f m" % np.linalg.norm(Cs[0] - Cs[1]))
        # "上"方向：自己标的双目（cam A = 原点）用 -y；Pose2Sim 世界坐标默认 z 朝上
        if args.up == "auto":
            up = -cams[0]["R"][1] if np.allclose(cams[0]["R"], np.eye(3)) else np.array([0, 0, 1.0])
        else:
            up = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1], "-y": [0, -1, 0]}[args.up]
    else:
        print("未提供标定文件：只做 2D 骨架。先运行 intrinsic + extrinsic 得到 3D。")
        up = np.array([0, 0, 1.0])
    head_tr = None
    if cams is not None:
        # 参考姿态：正对 cam1（cam1 光轴 = R 第三行）、头正直；按 z 改为当前姿态
        head_tr = HeadPoseTracker(world_head_ref(up, cams[0]["R"][2]), args.head_min_cutoff, args.head_beta)

    print(f"加载模型（{args.mode}, device={args.device}）...")
    workers = [PoseWorker(i, args.mode, args.device, args.model_dir, args.det_every) for i in range(len(srcs))]
    for w_ in workers:
        w_.start()

    viewer = Viewer3D(args.panel, up)
    avatar = HeadAvatar() if head_tr is not None else None
    viewer.avatar = avatar
    ui_show = dict(avatar=True, wire=False)  # h = 头模型开关，m = 2D 画面上的头模型线框
    filt = OneEuro(args.min_cutoff, args.beta)
    win = "stereo mocap  (START/STOP or r = record, z = zero head, h = head model, m = head wire, space=pause, q=quit)"
    ui = dict(toggle=False, rect=(0, 0, 0, 0))

    def on_mouse(ev, x, y, flags, offset_x):
        x0, y0, x1, y1 = ui["rect"]
        if ev == cv2.EVENT_LBUTTONDOWN and x0 <= x <= x1 and y0 <= y <= y1:
            ui["toggle"] = True
            return
        viewer.on_mouse(ev, x, y, flags, offset_x)

    def toggle_record():
        nonlocal recorder
        if recorder is None:
            vfps = None
            if args.record_video:
                vfps = args.fps if src.live else info[0][2] / args.video_step
            recorder = Recorder(args.out_dir, len(srcs), [str(s_) for s_ in srcs],
                                args.calib if cams is not None else None, vfps, [i_[:2] for i_ in info])
            ui["rec_t0"] = time.perf_counter()
            print("开始录制 ->", recorder.dir, flush=True)
        else:
            print("已保存 ->", recorder.close(), f"（{recorder.n} 帧）", flush=True)
            recorder = None
    disp_h = args.panel
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    recorder = None
    writer = None
    stats = dict(n=0, fps=[], lat=[], reproj=[], valid=[], sync=[], head_valid=[])
    t_start = time.perf_counter()
    last_print = t_start
    frame_i = 0
    paused = False
    hist_t = []
    try:
        while True:
            if not paused:
                r = src.read()
                if r is None:
                    break
                frames, ts = r
                t_cap = min(ts)
                for w_, f in zip(workers, frames):
                    w_.inq.put(f)
                res = [w_.outq.get() for w_ in workers]
                now = time.perf_counter()
                lat = (now - t_cap) * 1000
                hist_t.append(now)
                if len(hist_t) > 30:
                    hist_t.pop(0)
                fps = (len(hist_t) - 1) / (hist_t[-1] - hist_t[0]) if len(hist_t) > 2 else 0
                X = None
                head = None
                info_txt = []
                t_now = now if src.live else frame_i / max(info[0][2] / args.video_step, 1)
                if cams is not None and all(kp is not None for kp, _ in res):
                    Xraw, ok, err = triangulate(cams, [kp for kp, _ in res], [sc for _, sc in res], args.thr)
                    bad = ok & (err > args.max_reproj)
                    Xraw[bad] = np.nan
                    X = filt(Xraw, t_now)
                    head = head_tr.update(Xraw, t_now)  # 头部用未平滑的点，平滑在旋转上做
                elif head_tr is not None:
                    head = head_tr.update(None, t_now)
                if head is not None:
                    stats["head_valid"].append(head["valid"])
                    good = ok & ~bad
                    stats["valid"].append(good.sum())
                    if good.any():
                        stats["reproj"].append(float(np.median(err[good])))
                if recorder:
                    recorder.add(t_now, res, X, frames if args.record_video else None, head=head,
                                 head_zeroed=head_tr.zeroed if head_tr else False)
                stats["n"] += 1
                stats["fps"].append(fps)
                stats["lat"].append(lat)
                if src.live:
                    stats["sync"].append(abs(ts[0] - ts[1]) * 1000)
                frame_i += 1

                # ---------------- display
                views = []
                for ci, (f, (kp, sc)) in enumerate(zip(frames, res)):
                    v = f.copy()
                    draw_2d(v, kp, sc if sc is not None else None, args.thr)
                    if head is not None and cams is not None:
                        draw_head_axes_2d(v, cams[ci], head)
                        if ui_show["wire"] and head["valid"]:
                            avatar.project_wire(v, cams[ci], head["R"], head["center"])
                    s = disp_h / v.shape[0]
                    views.append(cv2.resize(v, (int(v.shape[1] * s), disp_h)))
                viewer.show_avatar = ui_show["avatar"]
                panel3d, _ = viewer.render(X, cams, head=head)
                if avatar is not None and ui_show["avatar"]:
                    ps = min(200, args.panel // 2)
                    draw_avatar_panel(panel3d, avatar, head, head_tr.zeroed, panel3d.shape[1] - ps - 8, 28, ps)
                canvas = np.hstack(views + [panel3d])
                y = 26
                txt = [f"FPS {fps:5.1f}   latency {lat:5.0f} ms   det {workers[0].t_det * 1000:.0f}ms pose {workers[0].t_pose * 1000:.0f}ms"]
                if src.live:
                    txt.append(f"cam fps {', '.join(f'{g.cam_fps():.0f}' for g in src.grabbers)}   sync dt {stats['sync'][-1]:.0f} ms")
                if X is not None:
                    txt.append(f"3D joints {stats['valid'][-1]}/26   reproj {stats['reproj'][-1] if stats['reproj'] else 0:.1f}px")
                    ang = joint_angles(X)
                    fmt = lambda v: f"{v:5.0f}" if np.isfinite(v) else "   --"
                    txt += ["  ".join(f"{k} {fmt(v)}" for k, v in list(ang.items())[i:i + 4]) for i in (0, 4)]
                if head is not None:
                    ref_s = "zeroed" if head_tr.zeroed else "vs cam1"
                    if head["valid"]:
                        yw, pt, rl = head["ypr"]
                        c = head["center"]
                        txt.append(f"HEAD ({ref_s})  yaw {yw:+6.1f}  pitch {pt:+6.1f}  roll {rl:+6.1f}   "
                                   f"pos {c[0]:+.2f} {c[1]:+.2f} {c[2]:+.2f} m   [z=zero x=unzero h=avatar m=wire]")
                    else:
                        txt.append(f"HEAD ({ref_s})  -- invalid (head points missing) --   [z=zero, x=unzero]")
                for t_ in txt:
                    put_text_outlined(canvas, t_, (10, y), 0.6, (0, 255, 255))
                    y += 24
                ui["rect"] = button_rect(canvas.shape[1], args.panel)
                draw_button(canvas, ui["rect"], recorder is not None, recorder.n if recorder else 0,
                            time.perf_counter() - ui.get("rec_t0", 0) if recorder else 0)
                if args.save_video:
                    if writer is None:
                        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                                 (canvas.shape[1], canvas.shape[0]))
                    writer.write(canvas)
                if args.snapshot and frame_i in args.snapshot:
                    cv2.imwrite(str(HERE / f"snapshot_{frame_i}.jpg"), canvas)

            if not args.no_show:
                cv2.imshow(win, canvas)
                cv2.setMouseCallback(win, on_mouse, canvas.shape[1] - args.panel)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                if key == ord("z") and head_tr is not None:
                    print("头部姿态置零" if head_tr.zero() else "头部姿态无效，无法置零", flush=True)
                if key == ord("h"):
                    ui_show["avatar"] = not ui_show["avatar"]
                if key == ord("m"):
                    ui_show["wire"] = not ui_show["wire"]
                if key == ord("x") and head_tr is not None:
                    head_tr.reset_zero()
                    print("头部姿态参考恢复为“正对 cam1”", flush=True)
                if key == ord("r") or ui["toggle"]:
                    ui["toggle"] = False
                    toggle_record()
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if args.record and recorder is None and frame_i == 1:
                toggle_record()
            if args.max_frames and frame_i >= args.max_frames:
                break
            if now - last_print > 2:
                last_print = now
                msg = f"[{frame_i}] fps {np.mean(stats['fps'][-30:]):.1f} latency {np.mean(stats['lat'][-30:]):.0f}ms"
                if stats["reproj"]:
                    msg += f" reproj {np.median(stats['reproj'][-30:]):.1f}px joints {np.mean(stats['valid'][-30:]):.1f}"
                print(msg, flush=True)
    finally:
        if recorder:
            print("已保存 ->", recorder.close(), f"（{recorder.n} 帧）")
        if writer:
            writer.release()
        for w_ in workers:
            w_.inq.put(None)
        src.close()
        cv2.destroyAllWindows()
    el = time.perf_counter() - t_start
    print("\n==== 汇总 ====")
    print(f"帧数 {stats['n']}  平均 FPS {stats['n'] / el:.1f}  延迟中位数 {np.median(stats['lat']) if stats['lat'] else 0:.0f} ms")
    if stats["reproj"]:
        print(f"3D 有效关节平均 {np.mean(stats['valid']):.1f}/26  重投影误差中位数 {np.median(stats['reproj']):.1f}px")
    if stats["sync"]:
        print(f"两路相机抓帧时间差中位数 {np.median(stats['sync']):.1f} ms")
    if stats["head_valid"]:
        print(f"头部姿态有效帧 {np.mean(stats['head_valid']) * 100:.0f}%")


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description="双目 webcam 实时动作捕捉")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--width", type=int, default=1280)
        p.add_argument("--height", type=int, default=720)
        p.add_argument("--fps", type=int, default=30)
        p.add_argument("--backend", default="dshow", choices=["dshow", "msmf", "any"])

    p = sub.add_parser("list", help="检测摄像头")
    common(p)
    p.add_argument("--max-index", type=int, default=8)

    def board(p):
        p.add_argument("--board", default="charuco:4x3",
                       help="charuco:4x3 = ChArUco 方格数(列x行)；9x6 = 普通棋盘内角点数")
        p.add_argument("--square", type=float, default=0.055, help="格子边长(米)，以打印后实测为准")
        p.add_argument("--marker", type=float, default=None, help="ChArUco 内 ArUco 码边长(米)，默认 0.75×格子")
        p.add_argument("--dict", default="4X4_50", help="ArUco 字典")
        p.add_argument("--intri-dir", default=str(HERE / "calib"), help="内参文件夹")
        p.add_argument("--interval", type=float, default=0.7, help="自动采集最小间隔(秒)")
        p.add_argument("--novelty", type=float, default=0.08, help="与已采集姿态的最小差异，越大越挑剔")
        p.add_argument("--no-show", action="store_true")

    p = sub.add_parser("intrinsic", help="第 1 步：单个相机实时内参标定")
    common(p); board(p)
    p.add_argument("--cam", default="0", help="摄像头索引或视频")
    p.add_argument("--name", default=None, help="相机名，默认 cam<索引>")
    p.add_argument("--n", type=int, default=30, help="采集多少张后自动计算")
    p.add_argument("--from-images", default=None, help="不开相机，用已保存的内参图文件夹重新计算")
    p.add_argument("--dist-model", default="auto", choices=["auto", "k4", "k5", "rational"],
                   help="畸变模型：auto = 交叉验证在 k4 和 rational(广角) 之间选")

    p = sub.add_parser("extrinsic", help="第 2 步：多相机外参（固定内参）")
    common(p); board(p)
    p.add_argument("--cams", nargs="+", default=["0", "1"])
    p.add_argument("--names", nargs="+", default=None, help="与 intrinsic 的 --name 对应")
    p.add_argument("--n", type=int, default=15, help="每对相邻相机需要的共同样本数")
    p.add_argument("--no-refine", dest="refine", action="store_false", help="不做联合优化")
    p.add_argument("--out", default=str(HERE / "calib" / "Calib.toml"))
    p.add_argument("--from-images", default=None, help="不开相机，用已保存的外参图文件夹重新计算（如内参更新后）")

    p = sub.add_parser("run", help="实时动捕")
    common(p)
    p.add_argument("--cams", nargs="+", default=["0", "1"], help="摄像头索引或视频文件")
    p.add_argument("--calib", default=str(HERE / "calib" / "Calib.toml"), help="Calib.toml（Pose2Sim 格式）；不存在则只做 2D")
    p.add_argument("--calib-cams", nargs="+", default=None, help="使用标定文件中的哪些相机，如 cam_1 cam_2")
    p.add_argument("--mode", default="lightweight", choices=list(MODELS))
    p.add_argument("--device", default="cpu", help="cpu / cuda / dml(DirectML)")
    p.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--det-every", type=int, default=10, help="每 N 帧跑一次人体检测，其余帧用骨架跟踪框")
    p.add_argument("--thr", type=float, default=0.4, help="关键点置信度阈值")
    p.add_argument("--max-reproj", type=float, default=40, help="重投影误差超过此值(px)的关节丢弃")
    p.add_argument("--min-cutoff", type=float, default=1.5)
    p.add_argument("--beta", type=float, default=0.3)
    p.add_argument("--up", default="auto", choices=["auto", "x", "y", "-y", "z"])
    p.add_argument("--head-min-cutoff", type=float, default=1.0, help="头部姿态 One-Euro：越小越平滑")
    p.add_argument("--head-beta", type=float, default=0.5, help="头部姿态 One-Euro：越大转头跟得越快")
    p.add_argument("--panel", type=int, default=540, help="显示高度/3D 面板大小")
    p.add_argument("--out-dir", default=str(HERE / "recordings"))
    p.add_argument("--video-step", type=int, default=1, help="视频输入时每次跳几帧（测试用）")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--record", action="store_true", help="启动后立即开始录制")
    p.add_argument("--no-record-video", dest="record_video", action="store_false", help="录制时不保存原始视频")
    p.add_argument("--save-video", default=None)
    p.add_argument("--snapshot", type=int, nargs="*", default=None)
    p.add_argument("--no-show", action="store_true")

    args = ap.parse_args()
    {"list": cmd_list, "intrinsic": cmd_intrinsic, "extrinsic": cmd_extrinsic, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
