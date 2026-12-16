# -*- coding: utf-8 -*-
"""头部姿态合成数据自测（不需要相机、不需要标定）
   python test_head_pose.py
检查：已知旋转 → yaw/pitch/roll；双目投影+噪声+三角化 → 角度误差；置零；缺点退化；左右互换；突跳拒绝；平滑。"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stereo_mocap as sm  # noqa: E402

rng = np.random.default_rng(0)
FAIL = []


def check(name, cond, msg=""):
    print(("  OK   " if cond else "  FAIL ") + name + ("  " + msg if msg else ""))
    if not cond:
        FAIL.append(name)


def Rz(d):
    a = np.radians(d); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def Ry(d):
    a = np.radians(d); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rx(d):
    a = np.radians(d); c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def R_local(yaw, pitch, roll):
    """头部本地系 [前 左 上] 下的旋转；pitch+ = 抬头 → 绕左轴转 −pitch"""
    return Rz(yaw) @ Ry(-pitch) @ Rx(roll)


# 头部模型（本地系，米）：x 前, y 左, z 上；原点 = 双耳中点
HEAD_LOCAL = {
    0: [0.10, 0.0, -0.01],     # 鼻
    1: [0.085, 0.032, 0.025],  # 左眼
    2: [0.085, -0.032, 0.025],  # 右眼
    3: [0.0, 0.075, 0.0],      # 左耳
    4: [0.0, -0.075, 0.0],     # 右耳
    17: [0.0, 0.0, 0.13],      # 头顶（标准定义下上轴 = 头顶 − 双耳中点）
    18: [-0.03, 0.0, -0.15],   # 颈
}

# 世界 = cam1 坐标系（x 右, y 下, z 前）；人在 cam1 前方 2.5 m 正对 cam1
UP = np.array([0, -1.0, 0])
REF = sm.world_head_ref(UP, np.array([0, 0, 1.0]))
CENTER = np.array([0.1, -0.3, 2.5])


def make_X(yaw, pitch, roll, center=CENTER, noise=0.0):
    X = np.full((26, 3), np.nan)
    Rw = REF @ R_local(yaw, pitch, roll)
    for j, p in HEAD_LOCAL.items():
        X[j] = center + Rw @ np.array(p) + rng.normal(0, noise, 3)
    return X


def ang_err(a, b):
    return max(abs((x - y + 180) % 360 - 180) for x, y in zip(a, b))


print("1) 已知旋转（无噪声）")
check("参考姿态为右手正交", abs(np.linalg.det(REF) - 1) < 1e-9 and np.allclose(REF.T @ REF, np.eye(3)))
for ypr in [(0, 0, 0), (30, 0, 0), (-30, 0, 0), (0, 30, 0), (0, -30, 0), (0, 0, 30), (0, 0, -30),
            (20, 15, -10), (-45, -20, 25), (60, 10, 5)]:
    hf = sm.head_frame(make_X(*ypr))
    got = sm.euler_zyx(REF.T @ hf["R"])
    check(f"ypr={ypr}", ang_err(got, ypr) < 1e-6, f"-> ({got[0]:.3f}, {got[1]:.3f}, {got[2]:.3f})")

print("1b) 绕世界轴转 30°（物理意义）")
# 绕世界“上”轴转 +30°：从上往下看逆时针 = 向人的左边转 → yaw = +30
X0 = make_X(0, 0, 0)
Rw_up = cv2.Rodrigues(UP * np.radians(30))[0]
Xr = X0.copy()
Xr[list(HEAD_LOCAL)] = (Rw_up @ (X0[list(HEAD_LOCAL)] - CENTER).T).T + CENTER
got = sm.euler_zyx(REF.T @ sm.head_frame(Xr)["R"])
check("绕世界上轴 +30° → yaw +30", ang_err(got, (30, 0, 0)) < 1e-6, str(np.round(got, 3)))
# 鼻子朝向：yaw +30 后，人（面向 cam1，即 −z）的左边 = cam1 的 +x，鼻子应向 +x 偏
nose_dx = Xr[0, 0] - CENTER[0]
check("yaw+ 时鼻子朝人的左侧（cam1 画面 +x）", nose_dx > 0.04, f"nose dx={nose_dx:.3f}")
Xp = make_X(0, 30, 0)
check("pitch+ 时鼻子向上（cam1 −y）", Xp[0, 1] < CENTER[1], f"nose y={Xp[0, 1]:.3f} center y={CENTER[1]:.3f}")
Xr2 = make_X(0, 0, 30)
check("roll+ 时左耳高于右耳（头向右肩歪）", Xr2[3, 1] < Xr2[4, 1])

print("2) 双目投影 + 0.5 px 噪声 + 三角化")
K = np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]])
dist = np.array([-0.05, 0.01, 0, 0])
cam1 = dict(name="cam_1", K=K, dist=dist, R=np.eye(3), t=np.zeros((3, 1)))
R2 = cv2.Rodrigues(np.array([0, np.radians(-20), 0]))[0]
C2 = np.array([0.9, 0, 0.0])
cam2 = dict(name="cam_2", K=K, dist=dist, R=R2, t=(-R2 @ C2).reshape(3, 1))
cams = [cam1, cam2]
errs = []
for _ in range(200):
    ypr = tuple(rng.uniform([-60, -30, -25], [60, 30, 25]))
    X = make_X(*ypr)
    pts2d, scores = [], []
    for c in cams:
        x = np.nan_to_num(X)
        p, _ = cv2.projectPoints(x, cv2.Rodrigues(c["R"])[0], c["t"], c["K"], c["dist"])
        pts2d.append(p.reshape(-1, 2) + rng.normal(0, 0.5, (26, 2)))
        s = np.zeros(26); s[list(HEAD_LOCAL)] = 0.9
        scores.append(s)
    Xt, ok, err = sm.triangulate(cams, pts2d, scores, 0.4)
    hf = sm.head_frame(Xt)
    if hf is None:
        errs.append(np.inf); continue
    errs.append(ang_err(sm.euler_zyx(REF.T @ hf["R"]), ypr))
errs = np.array(errs)
check("三角化后角度误差中位数 < 3°（2.5 m 处 0.5 px 噪声 ≈ 4 mm 深度误差，头宽仅 15 cm）", np.median(errs) < 3, f"median {np.median(errs):.2f}°  p95 {np.percentile(errs, 95):.2f}°  max {errs.max():.2f}°")

print("3) 缺点退化 / 无效")
X = make_X(25, 10, -5)
Xe = X.copy(); Xe[[3, 4]] = np.nan
hf = sm.head_frame(Xe)
e = ang_err(sm.euler_zyx(REF.T @ hf["R"]), (25, 10, -5))
check("无耳 → 用双眼（默认偏移，模型与默认一致）", hf is not None and hf["src"] == "eyes+top" and e < 1e-6, f"err {e:.2f}°")
Xn = X.copy(); Xn[17] = np.nan
hf = sm.head_frame(Xn)
e = ang_err(sm.euler_zyx(REF.T @ hf["R"]), (25, 10, -5))
check("无头顶 → 用颈（默认偏移）", hf is not None and hf["src"] == "ears+neck" and e < 1e-6, f"err {e:.2f}°")
# 另一个人：五官位置和平均模型不同 → 默认偏移有误差，在线学习后应消除
OTHER = {0: [0.11, 0.0, 0.0], 1: [0.09, 0.03, 0.045], 2: [0.09, -0.03, 0.045], 3: [0.0, 0.07, 0.0],
         4: [0.0, -0.07, 0.0], 17: [0.0, 0.0, 0.12], 18: [-0.05, 0.0, -0.14]}


def make_other(yaw, pitch, roll, drop=()):
    Xo = np.full((26, 3), np.nan)
    Rw = REF @ R_local(yaw, pitch, roll)
    for j, p in OTHER.items():
        if j not in drop:
            Xo[j] = CENTER + Rw @ np.array(p)
    return Xo


e_def = ang_err(sm.euler_zyx(REF.T @ sm.head_frame(make_other(10, 5, 0, drop=(3, 4)))["R"]), (10, 5, 0))
tr = sm.HeadPoseTracker(REF, min_cutoff=1e3, beta=0)  # 关掉平滑，只看几何
for i in range(100):
    tr.update(make_other(*rng.uniform([-40, -20, -15], [40, 20, 15])), i)  # 时间间隔 1 s：不触发突跳拒绝
out = tr.update(make_other(10, 5, 0, drop=(3, 4)), 101)
e_learn = ang_err(out["ypr"], (10, 5, 0))
check("退化组合偏移在线学习（无耳 → 双眼）", e_learn < 1.0 and e_learn < e_def,
      f"默认偏移误差 {e_def:.1f}° → 学习后 {e_learn:.2f}°")
out = tr.update(make_other(-20, 0, 10, drop=(17,)), 102)
e_n = ang_err(out["ypr"], (-20, 0, 10))
check("退化组合偏移在线学习（无头顶 → 颈）", e_n < 1.0, f"学习后 {e_n:.2f}°")

Xb = X.copy(); Xb[[1, 2, 3, 4]] = np.nan
check("无耳无眼 → 无效", sm.head_frame(Xb) is None)
Xc = X.copy(); Xc[[17, 18]] = np.nan
check("无头顶无颈 → 无效", sm.head_frame(Xc) is None)
Xs = X.copy(); Xs[3] = Xs[4]  # 两耳重合
Xs[[1, 2]] = np.nan
check("耳距不合理 → 无效", sm.head_frame(Xs) is None)

print("4) 左右标签互换（背身/误检）")
Xw = X.copy(); Xw[[1, 2, 3, 4]] = X[[2, 1, 4, 3]]
hf = sm.head_frame(Xw)
check("左右互换时依据鼻子纠正", hf is not None and hf["flipped"]
      and ang_err(sm.euler_zyx(REF.T @ hf["R"]), (25, 10, -5)) < 1e-6)

print("5) 跟踪器：置零 / 平滑 / 突跳拒绝")
tr = sm.HeadPoseTracker(REF)
fps = 30.0
out = None
for i in range(60):  # 静止在 yaw 20 + 噪声
    out = tr.update(make_X(20, 5, 0, noise=0.002), i / fps)
check("未置零：相对 cam1 ≈ (20, 5, 0)", ang_err(out["ypr"], (20, 5, 0)) < 2.5, str(np.round(out["ypr"], 2)))
for i in range(60, 90):  # 置零前静止且无噪声，使参考姿态精确
    out = tr.update(make_X(20, 5, 0), i / fps)
check("置零成功", tr.zero())
for i in range(90, 120):
    out = tr.update(make_X(20, 5, 0, noise=0.002), i / fps)
check("置零后静止 ≈ 0", ang_err(out["ypr"], (0, 0, 0)) < 2.5, str(np.round(out["ypr"], 2)))
for i in range(120, 180):
    out = tr.update(make_X(50, 5, 0, noise=0.0), i / fps)
# 角度在“置零时的头部坐标系”下表示：参考姿态带 5° 抬头，绕世界上轴转 30° 在头部系里会带出 ~2.6° roll
exp = sm.euler_zyx(R_local(20, 5, 0).T @ R_local(50, 5, 0))
check("置零后再向左转 30° → 与解析值一致", ang_err(out["ypr"], exp) < 1.0,
      f"{np.round(out['ypr'], 2)} vs 解析 {np.round(exp, 2)}")
tr.reset_zero()
out = tr.update(make_X(50, 5, 0), 180 / fps)
check("取消置零 → 相对 cam1 ≈ (50, 5, 0)", ang_err(out["ypr"], (50, 5, 0)) < 1.0, str(np.round(out["ypr"], 2)))
# 平滑：静止 + 5 mm 点噪声
tr = sm.HeadPoseTracker(REF)
raw, sm_ = [], []
for i in range(300):
    X = make_X(0, 0, 0, noise=0.005)
    hf = sm.head_frame(X)
    raw.append(sm.euler_zyx(REF.T @ hf["R"]))
    sm_.append(tr.update(X, i / fps)["ypr"])
raw, sm_ = np.array(raw[30:]), np.array(sm_[30:])
check("平滑降低抖动", sm_.std(0).max() < raw.std(0).max() * 0.6,
      f"raw std {np.round(raw.std(0), 2)}  smoothed std {np.round(sm_.std(0), 2)}")
# 突跳：单帧 90°
tr = sm.HeadPoseTracker(REF)
for i in range(30):
    tr.update(make_X(0, 0, 0), i / fps)
o = tr.update(make_X(90, 0, 0), 30 / fps)
check("单帧 90° 突跳被拒绝（valid=False）", not o["valid"])
o = tr.update(make_X(0, 0, 0), 31 / fps)
check("下一帧恢复正常", o["valid"] and ang_err(o["ypr"], (0, 0, 0)) < 1.0)
for i in range(32, 45):
    o = tr.update(make_X(90, 0, 0), i / fps)
check("持续的大角度最终被接受", o["valid"])
o = tr.update(None, 46 / fps)
check("没有 3D 点 → 无效且不报错", not o["valid"])

print("6) 四元数 / 旋转矩阵互转")
ok_q = True
for _ in range(500):
    Rr = cv2.Rodrigues(rng.normal(0, 1.5, 3))[0]
    ok_q &= np.allclose(sm.quat_to_rot(sm.rot_to_quat(Rr)), Rr, atol=1e-9)
check("随机旋转往返一致", ok_q)

print("7) 头部三轴投影到 2D")
img = np.zeros((720, 1280, 3), np.uint8)
hd = dict(valid=True, center=CENTER, R=REF @ R_local(30, 0, 0))
sm.draw_head_axes_2d(img, cam1, hd)
red = (img[:, :, 2] > 200) & (img[:, :, 0] < 50)
ys, xs = np.nonzero(red)
c2d = cv2.projectPoints(CENTER.reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)[0].ravel()
check("前向轴（红）画出，且 yaw+30 时指向 cam1 画面右侧（人的左边）", red.sum() > 50 and xs.mean() > c2d[0],
      f"red px {red.sum()}, mean x {xs.mean() if len(xs) else 0:.0f} vs center {c2d[0]:.0f}")

print("\n全部通过" if not FAIL else f"\n失败 {len(FAIL)} 项: {FAIL}")
sys.exit(1 if FAIL else 0)
