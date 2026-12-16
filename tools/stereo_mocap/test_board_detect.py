# -*- coding: utf-8 -*-
"""ChArUco 远距离检测测试（不需要相机）：
把 4x3 板按不同像素大小、倾斜角，透视贴到真实摄像头画面上（加模糊、噪声、JPEG 压缩），
比较默认检测参数(old)与增强参数(new)的检出率、角点数、角点误差；再在没有板子的画面上检查误检。
   python test_board_detect.py [背景图 ...]
"""
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stereo_mocap as sm  # noqa: E402

rng = np.random.default_rng(1)
args = types.SimpleNamespace(board="charuco:4x3", square=0.055, marker=None, dict="4X4_50")
old, new = sm.Board(args, enhanced=False), sm.Board(args, enhanced=True)
bgs = [cv2.imread(str(p)) for p in (sys.argv[1:] or [HERE / "probe_cam0.jpg", HERE / "probe_cam1.jpg"])]
bgs = [b for b in bgs if b is not None]

# 板子图案（高分辨率），板上角点的像素位置
PX = 100  # 每格像素
board_img = old.board.generateImage((4 * PX, 3 * PX), marginSize=0, borderBits=1)
board_img = cv2.copyMakeBorder(board_img, PX // 2, PX // 2, PX // 2, PX // 2, cv2.BORDER_CONSTANT, value=255)
corner_src = old.obj[:, :2] / 0.055 * PX + PX // 2  # 角点在板图里的像素坐标（左上为原点，y 向下）
# OpenCV 的 board 坐标 y 向上还是向下：用一次正视检测校准
det = old.detect(cv2.cvtColor(board_img, cv2.COLOR_GRAY2BGR))
if det is not None:
    pts = det.pts.reshape(-1, 2)
    if np.abs(pts - corner_src[det.ids]).max() > 2:
        corner_src[:, 1] = board_img.shape[0] - corner_src[:, 1]
    assert np.abs(det.pts.reshape(-1, 2) - corner_src[det.ids]).max() < 2, "角点映射不对"


def render(bg, width_px, tilt_deg, center):
    """板子宽 width_px（外框，含白边）、绕竖直轴倾斜 tilt_deg，贴到 bg 上"""
    h, w = board_img.shape
    s = width_px / w
    t = np.radians(tilt_deg)
    hw, hh = w * s / 2, h * s / 2
    # 简单透视：绕竖直轴旋转，近边放大远边缩小
    k = 0.35 * np.sin(t)
    dx = hw * np.cos(t)
    dst = np.float32([[-dx, -hh * (1 - k)], [dx, -hh * (1 + k)], [dx, hh * (1 + k)], [-dx, hh * (1 - k)]]) + np.float32(center)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(src, dst)
    big = cv2.warpPerspective(board_img, H, (bg.shape[1], bg.shape[0]), flags=cv2.INTER_AREA,
                              borderValue=0)
    mask = cv2.warpPerspective(np.full_like(board_img, 255), H, (bg.shape[1], bg.shape[0]))
    out = bg.copy()
    # 打印纸不是纯白纯黑：压到 40–215，加一点光照不均
    g = (big.astype(np.float32) / 255 * 175 + 40)[..., None]
    out = np.where(mask[..., None] > 128, g, out).astype(np.uint8)
    out = cv2.GaussianBlur(out, (0, 0), 0.8)
    out = np.clip(out + rng.normal(0, 3, out.shape), 0, 255).astype(np.uint8)
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)
    gt = cv2.perspectiveTransform(corner_src.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
    return out, gt


def run(board, img, gt):
    t = time.perf_counter()
    d = board.detect(img)
    dt = time.perf_counter() - t
    if d is None:
        return 0, np.nan, dt
    e = np.linalg.norm(d.pts.reshape(-1, 2) - gt[d.ids], axis=1)
    return len(d.ids), float(np.median(e)), dt


print(f"每格像素 = 板子在画面里一个格子的宽度；4x3 板共 6 个角点；每档 {len(bgs)} 张背景 × 4 个倾角(0/25/45/60°) × 3 个位置")
print(f"{'格宽px':>6} | {'old 检出率':>9} {'角点':>5} {'误差px':>6} | {'new 检出率':>9} {'角点':>5} {'误差px':>6}")
res = {}
times = {"old": [], "new": []}
for cell in [40, 30, 24, 20, 17, 15, 13, 11, 10, 9, 8, 7, 6]:
    row = {"old": [], "new": []}
    for bg in bgs:
        for tilt in (0, 25, 45, 60):
            for _ in range(3):
                c = np.array([rng.uniform(250, bg.shape[1] - 250), rng.uniform(150, bg.shape[0] - 150)])
                img, gt = render(bg, cell * (4 + 1), tilt, c)
                for name, b in (("old", old), ("new", new)):
                    n, e, dt = run(b, img, gt)
                    row[name].append((n, e))
                    times[name].append(dt)
    out = []
    for name in ("old", "new"):
        r = np.array(row[name], dtype=float)
        hit = r[:, 0] >= 4
        out.append((hit.mean(), r[hit, 0].mean() if hit.any() else 0, np.nanmedian(r[hit, 1]) if hit.any() else np.nan))
    res[cell] = out
    print(f"{cell:6d} | {out[0][0] * 100:8.0f}% {out[0][1]:5.1f} {out[0][2]:6.2f} | {out[1][0] * 100:8.0f}% {out[1][1]:5.1f} {out[1][2]:6.2f}")


def min_cell(k, thr=0.8):
    ok = [c for c, v in res.items() if v[k][0] >= thr]
    return min(ok) if ok else None


print(f"\n平均耗时/帧: old {np.mean(times['old']) * 1000:.0f} ms, new {np.mean(times['new']) * 1000:.0f} ms")
mo, mn = min_cell(0), min_cell(1)
print(f"检出率 ≥80% 的最小格宽: old {mo} px, new {mn} px")
for name, fx in (("cam1 广角 fx≈574", 574), ("cam2 C270 fx≈1450", 1450)):
    for sq in (0.055, 0.09):
        f = lambda c: f"{fx * sq / c:.1f} m" if c else "-"
        print(f"  {name}, 格子 {sq * 1000:.0f} mm：正对时最大距离 old {f(mo)} → new {f(mn)}")

# 误检：没有板子的真实画面
fp = {"old": 0, "new": 0}
n_img = 0
for p in list(HERE.glob("probe_cam*.jpg")) + list(HERE.glob("snapshot*.jpg")):
    img = cv2.imread(str(p))
    if img is None:
        continue
    for flip in (False, True):
        im = cv2.flip(img, 1) if flip else img
        n_img += 1
        for name, b in (("old", old), ("new", new)):
            if b.detect(im) is not None:
                fp[name] += 1
print(f"\n误检（{n_img} 张无板画面）: old {fp['old']}, new {fp['new']}")
