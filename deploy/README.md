# PoseAssess 一键安装（Windows 10/11，64 位）

## 1. 下载

- 分支页面：<https://github.com/coconuts1993/PoseAssess/tree/claude/project-thread-matvym>
  打开后点 **Code → Download ZIP**。
- ZIP 直链：<https://github.com/coconuts1993/PoseAssess/archive/refs/heads/claude/project-thread-matvym.zip>
- 仓库是私有的，需要用有权限的 GitHub 账号登录才能下载。合作方没有权限时，直接把这个 ZIP 发给对方即可。

下载后先在 ZIP 上 **右键 → 属性 → 勾选「解除锁定」→ 确定**，再解压到路径短一点的位置，例如
`D:\PoseAssess`。解压出来的文件夹名是 `PoseAssess-claude-project-thread-matvym`，可以随意改名。

## 2. 安装

1. 双击 `deploy\install_poseassess.bat`。
2. 等它跑完 7 步。第一次需要联网，大约 10–20 分钟，占用约 4–6 GB（其中模型约 1.2 GB）。
3. 完成后桌面会出现 **PoseAssess** 快捷方式。也可以直接双击文件夹里的 `PoseAssess.bat`。

不需要管理员权限，也不需要事先装 Python。所有东西都装在这个文件夹里：

| 位置 | 内容 |
|---|---|
| `.tools\uv-…\` | uv 包管理器（从 GitHub 下载） |
| `.tools\python\` | 私有的 Python 3.11 |
| `.venv\` | 全部 Python 包（版本固定在 `requirements-portable.txt`） |
| `%USERPROFILE%\.cache\rtmlib\` | 2D 姿态模型（rtmlib 自己的模型目录，离线流程和 Live 3D 页面都用它） |
| `install.log` | 安装日志，出问题时发给我们 |

再运行一次安装程序就是修复 / 更新，已经装好的部分会跳过。

## 3. 选项

在这个文件夹里打开命令行（地址栏输入 `cmd` 回车），例如：

```
deploy\install_poseassess.bat -Gpu cpu -Models fast,medium
```

| 选项 | 说明 |
|---|---|
| `-Gpu auto` | 默认。有 NVIDIA / AMD / Intel Arc 显卡时用 DirectML，否则用 CPU |
| `-Gpu dml` | DirectML：任何支持 DirectX 12 的显卡，不需要另外装东西 |
| `-Gpu cuda` | NVIDIA CUDA 13（多下载约 2 GB，需要 580 以上的显卡驱动）。一般 DirectML 就够了 |
| `-Gpu cpu` | 只用 CPU |
| `-Models fast,medium` | 只预下载这些档位的模型（默认四档全部下载）。没下载的档位第一次使用时会自动下载（需要联网） |
| `-SkipModels` | 不预下载模型 |
| `-Recreate` | 删掉 `.venv` 重新安装所有包 |
| `-NoShortcut` | 不创建桌面快捷方式 |

## 4. 模型档位

| 档位 | PoseAssess 里的名字 | 2D 模型 + 人体检测 | 关键点 | 适合 |
|---|---|---|---|---|
| fast | Fast | RTMPose-s 256×192 + YOLOX-tiny | HALPE_26 | 实时，普通电脑 |
| medium | Medium（默认） | RTMPose-m 256×192 + YOLOX-m | HALPE_26 | 有显卡时实时 |
| accurate | Accurate | RTMPose-x 384×288 + YOLOX-x | HALPE_26 | 离线，身体最准 |
| latest | Latest / Whole body | RTMW-x 384×288（及 RTMW-x-l 256×192）+ YOLOX-m | COCO_133（含 68 个面部点和手） | 全身 + 面部 + 手，头部姿态 |

## 5. 没有网络的电脑

在一台有网络的电脑上装好后，把整个 PoseAssess 文件夹和 `%USERPROFILE%\.cache\rtmlib` 一起拷到目标电脑
（`rtmlib` 文件夹放到目标电脑同样的位置）。文件夹可以放在任何路径，`PoseAssess.bat` 启动时会自动修正 Python 路径。

## 6. 常见问题

- **双击后窗口一闪就没了 / 被 Windows 拦截**：ZIP 没有「解除锁定」。按第 1 节解除锁定后重新解压，或者在蓝色提示框里点「更多信息 → 仍要运行」。
- **下载很慢或失败**：检查网络 / 代理后再运行一次安装程序，已下载的部分不会重复下载。
- **公司电脑装不了**：把 `install.log` 发给我们。
