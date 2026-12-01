"""Step 5-6：由视差图生成点云，用左图颜色着色，保存为 PCD 和 PLY，并可显示。

用法：python step6_pointcloud.py [--method raft] [--show]
输出：output/pointcloud/<编号>_<方法>.pcd / .ply（坐标单位：米，左相机坐标系）
原理：Q 矩阵把 (x, y, 视差 d) 反投影成 (X, Y, Z)，Z = f·B / d。
"""
import argparse

import cv2
import numpy as np

import config as C
from stereo_core import load_calib, disp_to_points, save_ply, save_pcd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="raft", help="用哪种方法的视差：sgbm / raft / realtime / eth3d")
    ap.add_argument("--show", action="store_true", help="用 Open3D 显示点云")
    a = ap.parse_args()

    Q = load_calib()["Q"]
    files = sorted(C.DISP_DIR.glob(f"*_{a.method}.npy"))
    if not files:
        raise RuntimeError(f"没有 {a.method} 的视差文件，先运行 step5_disparity.py")
    C.CLOUD_DIR.mkdir(parents=True, exist_ok=True)
    last = None
    for f in files:
        n = f.stem.split("_")[0]
        disp = np.load(f)
        color = cv2.imread(str(C.RECT_DIR / f"left_{n}.png"))
        pts, rgb = disp_to_points(disp, Q, color)
        save_pcd(C.CLOUD_DIR / f"{n}_{a.method}.pcd", pts, rgb)
        save_ply(C.CLOUD_DIR / f"{n}_{a.method}.ply", pts, rgb)
        z = pts[:, 2]
        print(f"✅ {n}: {len(pts)} 个点，深度 {z.min():.3f}~{z.max():.3f} m → {n}_{a.method}.pcd / .ply")
        last = C.CLOUD_DIR / f"{n}_{a.method}.ply"

    if a.show and last:
        import open3d as o3d
        from stereo_core import o3d_read
        pcd = o3d_read(o3d.io.read_point_cloud, last)
        pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])  # 翻转成 Y 向上，便于观察
        o3d.visualization.draw_geometries([pcd], window_name=last.name)
    print(f"点云在 {C.CLOUD_DIR}，也可以用 CloudCompare 打开")


if __name__ == "__main__":
    main()
