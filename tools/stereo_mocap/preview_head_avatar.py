# -*- coding: utf-8 -*-
"""生成头像效果图 head_avatar_preview.png（合成数据，不需要相机/标定），并测渲染耗时。
   python preview_head_avatar.py"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stereo_mocap as sm  # noqa: E402

HEAD_LOCAL = sm.HEAD_MODEL  # 平均头部模型（本地系 x 前 y 左 z 上）


def _R(axis, d):
    return cv2.Rodrigues(np.array(axis, float) * np.radians(d))[0]


def R_local(yaw, pitch, roll):  # pitch+ = 抬头
    return _R([0, 0, 1], yaw) @ _R([0, 1, 0], -pitch) @ _R([1, 0, 0], roll)


REF = sm.world_head_ref(np.array([0, -1.0, 0]), np.array([0, 0, 1.0]))
CENTER = np.array([0.1, -0.3, 2.5])
K = np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]])
cam1 = dict(name="cam_1", K=K, dist=np.zeros(4), R=np.eye(3), t=np.zeros((3, 1)))
R2 = _R([0, 1, 0], -20)
cam2 = dict(name="cam_2", K=K, dist=np.zeros(4), R=R2, t=(-R2 @ np.array([0.9, 0, 0.0])).reshape(3, 1))


def skeleton(yaw, pitch, roll):
    """合成一个站着的人：头部按给定姿态，身体固定（世界 = cam1 坐标系，y 向下）"""
    X = np.full((26, 3), np.nan)
    Rw = REF @ R_local(yaw, pitch, roll)
    for j, p in HEAD_LOCAL.items():
        X[j] = CENTER + Rw @ np.array(p)
    up, left, fwd = REF[:, 2], REF[:, 1], REF[:, 0]
    neck = CENTER - up * 0.15
    body = {"Neck": neck, "LShoulder": neck + left * 0.19, "RShoulder": neck - left * 0.19,
            "Hip": neck - up * 0.5, "LHip": neck - up * 0.5 + left * 0.1, "RHip": neck - up * 0.5 - left * 0.1}
    body["LElbow"] = body["LShoulder"] - up * 0.28 + fwd * 0.05
    body["RElbow"] = body["RShoulder"] - up * 0.28 + fwd * 0.05
    body["LWrist"] = body["LElbow"] - up * 0.05 + fwd * 0.25
    body["RWrist"] = body["RElbow"] - up * 0.05 + fwd * 0.25
    for s_ in "LR":
        sg = 1 if s_ == "L" else -1
        body[f"{s_}Knee"] = body[f"{s_}Hip"] - up * 0.45 + fwd * 0.03
        body[f"{s_}Ankle"] = body[f"{s_}Knee"] - up * 0.43
        body[f"{s_}Heel"] = body[f"{s_}Ankle"] - up * 0.05 - fwd * 0.04
        body[f"{s_}BigToe"] = body[f"{s_}Ankle"] - up * 0.07 + fwd * 0.15 + left * sg * 0.02
        body[f"{s_}SmallToe"] = body[f"{s_}BigToe"] + left * sg * 0.04
    for n, p in body.items():
        X[sm.K[n]] = p
    return X


up = -cam1["R"][1]
cams = [dict(c, size=(1280, 720)) for c in (cam1, cam2)]
tr = sm.HeadPoseTracker(sm.world_head_ref(up, cam1["R"][2]), min_cutoff=1e3, beta=0)
viewer = sm.Viewer3D(540, up)
viewer.avatar = sm.HeadAvatar()
viewer.yaw, viewer.pitch = 35, 15

# 主画面：3D 视图 + 头像面板 + 投影到 cam1 合成画面的线框
yaw, pitch, roll = 35, -10, 8
X = skeleton(yaw, pitch, roll)
head = tr.update(X, 0.0)
panel3d, _ = viewer.render(X, cams, head=head)
sm.draw_avatar_panel(panel3d, viewer.avatar, head, False, 540 - 208, 28, 200)
view = np.full((720, 1280, 3), 70, np.uint8)
cv2.putText(view, "cam1 (synthetic) - press m: head wireframe", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
pts, _ = cv2.projectPoints(np.nan_to_num(X), np.zeros(3), np.zeros(3), cam1["K"], cam1["dist"])
sc = np.where(np.isfinite(X[:, 0]), 0.9, 0.0)
sm.draw_2d(view, pts.reshape(-1, 2), sc, 0.4)
sm.draw_head_axes_2d(view, cam1, head)
viewer.avatar.project_wire(view, cam1, head["R"], head["center"])
view = cv2.resize(view, (960, 540))
sm.put_text_outlined(view, f"HEAD (vs cam1) yaw {head['ypr'][0]:+.1f} pitch {head['ypr'][1]:+.1f} roll {head['ypr'][2]:+.1f}",
                     (10, 80), 0.6, (0, 255, 255))
top = np.hstack([view, panel3d])

# 一排头像面板：不同姿态
strip = []
for ypr in [(0, 0, 0), (40, 0, 0), (-40, 0, 0), (0, 25, 0), (0, -25, 0), (0, 0, 25), (30, -15, 10)]:
    t2 = sm.HeadPoseTracker(sm.world_head_ref(up, cam1["R"][2]), min_cutoff=1e3, beta=0)
    h2 = t2.update(skeleton(*ypr), 0.0)
    tile = np.zeros((184, 184, 3), np.uint8)
    sm.draw_avatar_panel(tile, sm.HeadAvatar(), h2, False, 7, 7, 170)
    strip.append(tile)
# 无效时：变灰
t3 = sm.HeadPoseTracker(sm.world_head_ref(up, cam1["R"][2]))
av3 = sm.HeadAvatar()
tile = np.zeros((184, 184, 3), np.uint8)
sm.draw_avatar_panel(tile, av3, t3.update(None, 0.0), False, 7, 7, 170)
strip.append(tile)
strip = np.hstack(strip)
strip = cv2.copyMakeBorder(strip, 0, 0, 0, top.shape[1] - strip.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20))
cap = np.full((34, top.shape[1], 3), 20, np.uint8)
cv2.putText(cap, "avatar panel: yaw 0 | yaw +40 (turn left) | yaw -40 | pitch +25 (up) | pitch -25 | roll +25 | (30,-15,10) | invalid",
            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
out = np.vstack([top, cap, strip])
cv2.imwrite(str(HERE / "head_avatar_preview.png"), out)
print("saved", HERE / "head_avatar_preview.png", out.shape)

# 渲染耗时
t0 = time.perf_counter()
for i in range(100):
    viewer.yaw += 1
    p, _ = viewer.render(X, cams, head=head)
    sm.draw_avatar_panel(p, viewer.avatar, head, False, 540 - 208, 28, 200)
t1 = time.perf_counter()
for i in range(100):
    viewer.avatar.project_wire(np.zeros((720, 1280, 3), np.uint8), cam1, head["R"], head["center"])
t2 = time.perf_counter()
print(f"3D 视图 + 头像面板: {(t1 - t0) * 10:.1f} ms/帧；2D 线框投影: {(t2 - t1) * 10:.1f} ms/路")
