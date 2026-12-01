# 双目视觉三维重建与测量

用自己的双目相机完成：图像采集 → 标定 → 极线校正 → 立体匹配（传统 SGBM + 深度学习 RAFT-Stereo）→ 点云 → 三维模型，以及**实时深度图、实时点云**和**毫米级测量精度验证**。

- 相机：HBVCAM-W202011HD V33，2560×720 左右并排（单目 1280×720），基线约 61 mm
- 棋盘：6×9 个方格 → **8×5 内角点，方格 29 mm**（在 `config.py` 修改）
- 深度学习匹配：[RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo)（3DV 2021 最佳学生论文，KITTI 2015 立体匹配榜单上的开源方法），只做推理，不训练；代码在 `raft_stereo/`（MIT 协议）
- 显卡：RTX 4060 / 4070 等 8 GB 显存即可；没有 CUDA 会退回 CPU（很慢，只适合跑单张）

## 目录

```
config.py            相机编号、分辨率、棋盘尺寸、目录、深度范围
stereo_core.py       公共模块：相机、标定读写、极线校正、SGBM、RAFT-Stereo、深度图、点云、测量
step1_2_capture.py   Step 1-2  采集并切分左右图（单目标定图 / 双目标定图 / 场景图）
step3_calibrate.py   Step 3    先标内参、再标外参；可导入旧图；给出合格判断
step4_rectify.py     Step 4    极线校正，统计左右对应点行差
step5_disparity.py   Step 4    立体匹配：SGBM 与 RAFT-Stereo，输出视差图和对比图
step6_pointcloud.py  Step 5-6  生成着色点云 .pcd / .ply
step7_mesh.py        Step 7    泊松重建三角网格 .ply / .obj / .stl
step8_measure.py     精度验证  绝对精度 + 重复精度，自动出表格和误差曲线
realtime.py          实时深度图 + 实时点云（OpenCV / Open3D 窗口）
web_ui.py            Web 操作界面（推荐，上面所有功能都能点按钮完成）
download_weights.py  下载 RAFT-Stereo 权重
calib/               标定结果 stereo_calibration.xml
data/ output/ weights/   采集的图、结果、权重（不进 git）
```

## 1. 安装

```bash
# ① CUDA 版 PyTorch（4060/4070 都用这一行；已装过可跳过）
pip install torch --index-url https://download.pytorch.org/whl/cu121
# ② 其他依赖（如果装过 opencv-python，先卸载，避免和 contrib 版冲突）
pip uninstall -y opencv-python
pip install -r requirements.txt
# ③ 权重（默认下载 精度版 middlebury + 实时版 realtime，国内走 hf-mirror 镜像）
python download_weights.py
```

检查显卡：`python -c "import torch; print(torch.cuda.is_available())"` 输出 `True` 即可。

画面卡（预览左上角帧率只有个位数）：先跑 `python cam_probe.py`，默认 `CAM_BACKEND = "auto"` 会自动试 msmf 和 dshow 并选快的；还卡就跑它看两种后端和格式的实测帧率。

相机编号默认 1（笔记本自带摄像头一般是 0），打不开就在命令后加 `--cam 0` 或改 `config.py` 的 `CAM_INDEX`。

## 2. Web 界面（推荐）

```bash
python web_ui.py
```

浏览器打开 http://127.0.0.1:5000 ：

- 画面：原始左右图 / 极线校正 / 校正左图（点两点实时测距）/ **实时深度图（米）** / 实时视差
- 实时三维点云不在网页里，运行 `python realtime.py --cloud`
- ① 标定：拍单目图和双目图对、**导入旧标定图**、一键标定并给出合格结论和校正效果图
- ② 三维重建：拍照 → SGBM 与 RAFT 对比 → 下载 PLY / PCD / OBJ / STL
- ③ 测量：棋盘或两点连续测 N 次，一键生成误差表和误差曲线

实时算法可选 RAFT 实时版 / 精度版 / SGBM；卡顿就把分辨率选“0.5 倍”。

## 3. 命令行流程（对应实验 Step 1-7）

### Step 1-3 标定（先单目标内参，再双目标外参）

```bash
python step1_2_capture.py mono       # ① 单目图 → data/mono_left、data/mono_right
python step1_2_capture.py calib      # ② 双目图对 → data/calib（左右都检测到棋盘才能保存）
python step3_calibrate.py            # ③ 标定，终端直接给出 合格/不合格
python step3_calibrate.py --import D:/旧标定图   # 也可以导入以前拍的图（逐张检查，合格才用）
```

图片放哪：

| 文件夹 | 内容 | 用途 |
|---|---|---|
| `data/mono_left/` | `left_000.png` … | 只算左相机内参 |
| `data/mono_right/` | `right_000.png` … | 只算右相机内参 |
| `data/calib/` | `left_000.png` + `right_000.png` … 同编号成对 | 外参，左右图也加入各自内参 |

拍法（棋盘贴硬板，**放稳再拍**，卷帘快门晃动会让误差变大）：
- **单目图**：左右各 15~25 张。棋盘只需出现在一个相机里，**尽量推到该相机画面的四角和边缘**（双目图很难拍到这些位置，畸变靠它们才估得准）；距离 0.3~1.2 m，倾斜 15~30°。mono 模式下空格保存检测到棋盘的那一侧，`l` 只存左、`r` 只存右。
- **双目图对**：15~30 对，两个相机都要看到完整棋盘，覆盖不同远近、位置和倾斜。
- 没拍单目图也能标定，内参就只用双目图对里的左右图。

导入旧图：同名的 `left_xxx`/`right_xxx` 和 2560×720 左右并排整帧算双目图对；单独的 `left_xxx` 或 `right_xxx`（如老师示例的 left_mono、right_mono 文件夹）算单目图；只有一侧拍全棋盘的图对，那一侧转为单目图。没拍全棋盘、模糊、分辨率不对的自动剔除。

合格标准（脚本自动判断）：左/右内参 RMS < 1.0 px、双目 RMS < 1.0 px（< 0.5 px 为优秀）、基线 55~67 mm、左右各自角点覆盖九宫格至少 7 格、有效双目图对 ≥ 10。误差超过 `--drop`（默认 1.0 px）的单张/单对会自动剔除后重标，每张误差写在 `calib/calib_report.txt`。

标定顺序：① 左右相机分别 `calibrateCamera` 求内参 K 和畸变 D（单目图 + 双目图中该侧的图）；② `stereoCalibrate(CALIB_FIX_INTRINSIC)` 固定内参，只用双目图对求 R、T、E、F；③ `stereoRectify` 求 R1、R2、P1、P2、Q。先内参后外参的原因：外参只有 6 个自由度，如果和内参、畸变一起优化，误差会在它们之间互相“抵消”，得到看似 RMS 小但基线、焦距不对的解；先用大量单目图把内参定准，再只解外参更稳定。

### Step 4-7 重建

```bash
python step1_2_capture.py scene      # 拍几对场景
python step4_rectify.py              # 极线校正 → output/rectified
python step5_disparity.py            # SGBM + RAFT 对比 → output/disparity/*_compare.png
python step6_pointcloud.py --show    # 着色点云 → output/pointcloud/*.pcd / *.ply
python step7_mesh.py --show          # 三维模型 → output/mesh/*_mesh.ply / .obj / .stl
```

`step5_disparity.py --method raft --scale 0.5` 可单独跑某种方法、缩小推理。结果也可以用 [CloudCompare](https://www.cloudcompare.org/) 打开。

### 实时重建

```bash
python realtime.py --cloud                  # 左图 + 实时深度图，另开窗口显示实时点云
python realtime.py --method raft --scale 0.5
```

按 `s` 保存当前帧的深度图和点云。

### 测量精度验证

```bash
python step8_measure.py board --method raft            # 棋盘：真值 宽 203 / 高 116 / 对角 233.8 mm
python step8_measure.py points --method raft --true 150 # 任意物体：在图上点两个端点，填尺子量的真值
python step8_measure.py report                          # 汇总 → output/measure/
```

- 绝对精度：同一位置 n 次测量的均值与真值之差（mm、%）
- 重复精度：同一位置 n 次测量的标准差 σ 和极差
- 建议在 0.4 / 0.6 / 0.8 / 1.0 m 各测一组，SGBM 和 RAFT 各测一遍，`report` 会画出误差随距离变化曲线和重复性箱线图
- 理论深度误差 ΔZ ≈ Z²·Δd /(f·B)：距离越远误差越大，基线和焦距越大越准

## 4. 原理速记

- 视差 d = xL − xR；深度 Z = f·B / d；`reprojectImageTo3D(disp, Q)` 一步得到 (X, Y, Z)
- SGBM：代价计算 + 多方向动态规划聚合 + 左右一致性检查，本工程再加 WLS 滤波平滑；弱纹理、反光处容易出空洞
- RAFT-Stereo：特征提取 → 1D 全像素相关体 → 多分辨率 GRU 迭代更新视差，弱纹理区域也能给出稠密结果
