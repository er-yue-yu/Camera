"""全局配置：相机、棋盘格、目录。所有脚本和 Web 界面共用这一份。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------- 相机（HBVCAM-W202011HD V33，左右并排输出） ----------------
CAM_INDEX = 1            # 摄像头编号；笔记本自带摄像头一般是 0，外接双目常是 1
CAM_BACKEND = "dshow"   # Windows 下的取图后端：dshow 或 msmf；卡的话先跑 python cam_probe.py 看哪个快
FRAME_W, FRAME_H = 2560, 720   # 整帧分辨率，左右各 1280×720
IMG_W, IMG_H = FRAME_W // 2, FRAME_H

# ---------------- 棋盘格（与 3D_trace 相同） ----------------
BOARD_COLS, BOARD_ROWS = 8, 5   # 内角点数（6×9 个方格 → 8×5 个内角点）
SQUARE_MM = 29.0                # 方格边长，毫米（以尺子实测为准）

# ---------------- 目录 ----------------
DATA = ROOT / "data"
CALIB_IMG_DIR = DATA / "calib"        # 标定图：left_000.png / right_000.png
MONO_LEFT_DIR = DATA / "mono_left"    # 单目标定图（只用于左相机内参）：left_000.png …
MONO_RIGHT_DIR = DATA / "mono_right"  # 单目标定图（只用于右相机内参）：right_000.png …
SCENE_DIR = DATA / "scene"            # 重建用的场景图
OUT = ROOT / "output"
RECT_DIR = OUT / "rectified"
DISP_DIR = OUT / "disparity"
CLOUD_DIR = OUT / "pointcloud"
MESH_DIR = OUT / "mesh"
MEASURE_DIR = OUT / "measure"
CALIB_FILE = ROOT / "calib" / "stereo_calibration.xml"
WEIGHTS_DIR = ROOT / "weights"

# ---------------- 点云有效深度范围（米） ----------------
Z_MIN, Z_MAX = 0.2, 3.0   # 该相机可靠测距约 0.3~3 m
