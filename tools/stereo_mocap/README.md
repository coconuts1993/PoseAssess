# 双目 webcam 实时动作捕捉

两个 webcam → 每路 RTMPose 2D 骨架（HALPE-26）→ 双目 DLT 三角化 3D → One-Euro 平滑 → 膝/髋/肘/踝关节角。
另外输出**头部 3D 姿态**（yaw/pitch/roll + 头部中心位置），见下文“头部姿态”。

环境：`venv\`（Python 3.12，opencv-contrib-python、numpy、rtmlib、onnxruntime-directml、toml、scipy）；
模型放在 `models\`（4 个 onnx，没有该文件夹时退回 `E:\PoseAssess_Portable` 便携包里的模型）。
bat 都用 `%~dp0venv\Scripts\python.exe`。

## 标定板（A4 打印，选 100% / 实际大小）

| 文件 | 用途 | 规格 |
|---|---|---|
| `charuco_7x5_35mm_4X4_50_A4.pdf` | **内参**（2、3 步） | ChArUco 7x5 格，格子 35 mm，24 个角点 |
| `charuco_4x3_55mm_4X4_50_A4.pdf` | **外参**（4 步） | ChArUco 4x3 格，格子 55 mm，6 个角点，远处也看得清 |
| （自行放大打印）4x3、格子 90 mm | 外参，相机离得远时：`4b_extrinsic_big.bat`（`--square 0.09`） | A3 或 4 张 A4 拼接，布局同上；量实际格子边长 |

ChArUco 带 ArUco 码，有方向、被遮挡或只拍到一部分也能识别。打印后量一下底部 100 mm 刻度线；
不准就量格子实际边长，把 bat 里的 `--square`（单位米）改成实测值。纸要平贴在硬板上。
为什么内参不用 4x3：合成数据测试中，只用 4x3 板（每张 6 个点）标内参时，相机位置误差 2–5 cm、角度误差 2–3°；
换成 7x5 板标内参后降到约 1 cm、0.2–0.5°。外参继续用大格子的 4x3 板没问题。
需要别的尺寸：`python make_board_pdf.py --board charuco:6x4 --square 40`。

## 用法（标定分两步：先内参，再外参）

1. **`1_list_cameras.bat`**：列出能用的摄像头索引（每个索引会存一张 `probe_camN.jpg`）。
   “GoPro Webcam” 是虚拟摄像头，没连 GoPro 时画面全黑，会被标出来。
2. **`2_intrinsic_cam1.bat` / `3_intrinsic_cam2.bat`**：每台相机单独实时标定内参。
   用 7x5 ChArUco 板。把棋盘移到画面各处（四角、边缘）、
   不同距离和倾角；画面上绿色区域是已覆盖范围，右上实时显示 RMS。满 30 张自动计算，
   结果存 `calib\intrinsic_cam1.toml`。RMS < 0.5 px 很好，> 1 px 建议重做。内参只要相机焦距不变就不用重标。
   每张采到的棋盘图同时无损保存到 `calib\images\cam1\001.png …`（重拍时旧图自动改名备份）。想剔除坏图或换参数重算，不用再开相机：
   `python stereo_mocap.py intrinsic --from-images calib\images\cam1 --name cam1`
3. **`4_extrinsic.bat`**：外参。读取上一步的内参（固定不动），让棋盘被相邻相机同时看到，自动采集；
   每对相机两两标定，再从 cam1 串起来，最后做一次联合优化（bundle adjustment）。
   输出 `calib\Calib.toml`（Pose2Sim 格式，cam1 为坐标原点）。相机挪动后只需重做这一步。
4. **`5_run_live.bat`**：实时运行。窗口左边各路 2D 骨架，右边 3D 骨架（鼠标拖动旋转、滚轮缩放）。
   - 点画面上的 **START** 按钮（或按 `r`）开始录制，再点 **STOP** 结束。每次录制存成一个文件夹
     `recordings\session_日期_时间\`：
     - `cam1_2d.csv`、`cam2_2d.csv`：每路 2D 关键点（像素 x、y、置信度，HALPE-26 共 26 点）
     - `points3d.csv`、`points3d.trc`：3D 关键点（米，平滑后，坐标系同 Calib.toml；TRC 为 OpenSim/Pose2Sim 常用格式）
     - `cam1.mp4`、`cam2.mp4`：原始画面，方便以后离线重算（不需要时加 `--no-record-video`）
     - `head_pose.csv`：头部姿态（见下）
     - `Calib.toml` 副本和 `info.txt`（开始/结束时间、帧数）
   - `z` 把当前头部姿态设为 0°（之后的 yaw/pitch/roll 相对它），`x` 取消置零（恢复为“正对 cam1”）
   - `空格` 暂停，`q` 退出；退出时打印平均 FPS、延迟、重投影误差、两路抓帧时间差
   - 加 `--record` 则启动后直接开始录制

摄像头索引不是 0 和 1 时，在命令行给 bat 加参数覆盖即可，例如 `2_intrinsic_cam1.bat --cam 2`。

### 扩展到更多相机

全部流程支持 N 台相机，以 3 台为例：

```
python stereo_mocap.py intrinsic --cam 2 --name cam3
python stereo_mocap.py extrinsic --cams 0 1 2 --names cam1 cam2 cam3
python stereo_mocap.py run --cams 0 1 2
```

不要求每台相机都和 cam1 有重叠，只要相机之间两两连通（如 cam1–cam2、cam2–cam3）就能串起来。
也可以直接用 Pose2Sim / PoseAssess 已有的 Calib.toml：`run --calib 路径 --calib-cams cam_1 cam_2`。

## 常用参数（run）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--width/--height/--fps` | 1280 720 30 | 摄像头分辨率；两个 webcam 插同一个 USB 控制器带宽不够时改 640 480 |
| `--mode` | lightweight | `balanced` 更准但更慢 |
| `--det-every` | 10 | 每 N 帧跑一次人体检测，其余帧用骨架跟踪 |
| `--thr` | 0.4 | 关键点置信度阈值 |
| `--max-reproj` | 40 | 重投影误差超过 N 像素的关节丢掉 |
| `--min-cutoff/--beta` | 1.5 / 0.3 | One-Euro 平滑：cutoff 越小越平滑、beta 越大跟手越快 |
| `--calib-cams` | 全部 | 用标定文件里的哪两个相机，如 `cam_1 cam_2` |
| `--cams a.mp4 b.mp4` | | 也可以喂两个视频测试 |
| `--device` | cpu | `dml` 走显卡（DirectML，需 `onnxruntime-directml`）；`5_run_live.bat` 已默认 `dml` |
| `--head-min-cutoff/--head-beta` | 1.0 / 0.5 | 头部姿态平滑（四元数 One-Euro） |

## 头部姿态

用三角化后的 HALPE-26 头部点（0 鼻、1/2 左右眼、3/4 左右耳、17 头顶、18 颈）：

- 左右轴 = 右耳 − 左耳；上轴 = 头顶 − 双耳中点；前 = 上 × 右，用“鼻 − 双耳中点”检查方向
  （不一致说明左右标签反了，整体翻转；翻转后仍不一致判为无效）；再正交化。中心 = 双耳中点。
- 缺点时退化：耳朵缺 → 用双眼；头顶缺 → 用 双耳中点 − 颈。退化组合与标准定义差一个固定旋转
  （例如用双眼时上轴向后倾约 30°），程序对每种组合存一个偏移：默认值来自平均头部模型，
  只要标准组合与退化组合同一帧都可用就在线学习这个人的真实偏移，所以切换时角度不会跳。
- 角度（度）：`yaw` 绕头的上轴，+ = 向左转头；`pitch` + = 抬头；`roll` 绕前轴，+ = 头向右肩歪（ZYX 分解）。
  参考姿态默认是“正对 cam1、头正直”（世界上方向同 3D 视图）；按 `z` 后相对按下那一刻的头部姿态，
  角度在**参考头部坐标系**下表示。
- 平滑：对旋转四元数和中心做 One-Euro；点缺失、耳距/眼距不合理、单帧突跳 > 45° 时 `valid=0`、角度留空，不跳。
- 界面：3D 视图和两路 2D 画面上画头部三轴（红 = 前、绿 = 左、蓝 = 上），左上角显示 yaw/pitch/roll 和位置。
- `head_pose.csv` 列：`frame, time_s, valid, ref(cam1/zeroed), cx, cy, cz（m，世界系）, yaw_deg, pitch_deg, roll_deg,
  qw, qx, qy, qz, R00..R22`（四元数和旋转矩阵 = 头部相对世界系的姿态，列为 [前 左 上]，与参考无关）。
- 3D 头像：3D 视图里画一个跟随头部姿态转动的头模型（脸、眼、红鼻子、嘴、耳、头发），右上角小面板用固定视角
  只按 yaw/pitch/roll 显示（面对面看，人向左转 = 头像鼻子转向屏幕右边）。姿态无效时变灰并停在最后姿态。
  `h` 开关头模型，`m` 在两路 2D 画面上叠加头模型线框。效果图：`python preview_head_avatar.py` → `head_avatar_preview.png`。
- 没有标定文件时只有 2D，没有头部姿态。
- 合成数据自测：`venv\Scripts\python.exe test_head_pose.py`（已知旋转、双目投影+噪声+三角化、置零、退化、左右互换、突跳等）。
  2.5 m 处 0.5 px 噪声时角度误差中位数约 2°（头只有 15 cm 宽）；真实 2D 关键点噪声更大，靠平滑压抖动。

## 已做的验证（2026-12-16）

标定：用合成的 3 台相机棋盘视频（含畸变）测试，内参 fx 误差 < 0.3%，RMS 0.08–0.14 px；
外参 cam2、cam3 的位置误差约 1–4 mm（cam3 距离 cam1 0.92 m），说明两两标定 + 串联 + 联合优化正确。

实时管线：

本机没检测到真实 webcam，所以用 sub28 `squat_without_chair\withmarker` 的 cam1/cam2 GoPro 视频 + 已有 `calib-2d\Calib.toml` 当作两路输入：

- lightweight：26/26 关节都能三角化，重投影误差中位数 2.4 px，两路 2D 推理并行约 13–25 ms/帧（onnxruntime CPU）
- balanced：重投影误差 1.6 px，约 30 ms/帧
- 用视频测时 FPS 只有 10–15，瓶颈是解码 1080p/240fps 的 GoPro 视频，不是模型；实时 webcam 预计可接近 30 fps

注意：两个普通 webcam 没有硬件同步，程序取两路的最新帧，退出时会报告两路时间差（一般 < 1 帧）。快速动作时这会带来一点 3D 误差。

### COCONUTS 笔记本实测（2026-12-16，两个 USB webcam：HD webcam CMS-V43BK = 索引 0，Logi C270 = 索引 1）

- 两路同时 1280x720 MJPG：各约 24–25 fps（室内光线下），两路抓帧时间差中位数 11–21 ms。
  OpenCV 5 的 DSHOW 打开后再 `set(FOURCC)` 不生效（停在 YUY2，720p 只有 7–12 fps），已改为打开时传参数。
- RTMPose 推理（RTX 3070 Ti Laptop，DirectML）：lightweight 检测 5 ms + 姿态 4 ms；balanced 14 ms + 5 ms。
  CPU（onnxruntime）：lightweight 检测约 200 ms（!）+ 姿态 18 ms，只有 ~8 fps，所以用 `--device dml`。
- 实时 2D（无标定）：lightweight / balanced 都约 23 fps（被相机帧率限制），延迟中位数 26–33 ms。
- DirectML 下两路 PoseWorker 同时推理会卡死/崩溃，已改为全局锁串行（串行后仍 ~100 对帧/s）。
- 内参：自动跳过角点太少/共线的图（之前会让标定崩溃），固定 fx=fy，交叉验证在 k4/k5 畸变模型间选择；
  换一部分图焦距变化 > 3% 时提示“建议重拍”。cam1（广角）用 k5：RMS 0.45 px，fx 574。
- ChArUco 检测：默认参数检不全时，依次用亚像素+找回漏检码、激进阈值参数、2x 上采样再检。
  合成测试（`python test_board_detect.py`）：检出率 ≥80% 的最小格宽从 40 px 降到 20 px，即同一块板可识别距离约翻倍
  （55 mm 格：广角 cam1 约 0.8→1.6 m，C270 约 2→4 m；90 mm 格：1.3→2.6 m / 3.3→6.5 m），角点误差仍 < 0.5 px。

