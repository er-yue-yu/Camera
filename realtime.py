"""实时重建：相机画面 → 极线校正 → 立体匹配 → 实时深度图 + 实时点云。

用法：python realtime.py [--method realtime] [--scale 0.5] [--cloud]
  --method  realtime（RAFT 实时版，默认）/ raft（精度版）/ sgbm
  --scale   RAFT 推理缩放，0.5 更快
  --cloud   同时打开 Open3D 窗口显示实时点云
按键：s 保存当前帧的深度图和点云，q 退出。
"""
import argparse
import time

import cv2
import numpy as np

import config as C
import stereo_core as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="realtime")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--cloud", action="store_true")
    ap.add_argument("--cam", type=int, default=C.CAM_INDEX)
    a = ap.parse_args()

    rect = S.Rectifier(S.load_calib())
    matcher = S.make_matcher(a.method) if a.method == "sgbm" else S.make_matcher(a.method, scale=a.scale)
    cap = S.open_camera(a.cam)

    vis = pcd = None
    if a.cloud:
        import open3d as o3d
        vis = o3d.visualization.Visualizer()
        vis.create_window("实时点云", 960, 540)
        pcd = o3d.geometry.PointCloud()
        flip = np.diag([1, -1, -1]).astype(np.float64)  # 翻转成 Y 向上、面向相机
        first = True

    fps, t0 = 0.0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        L, R = rect(*S.split_frame(frame))
        disp = matcher(L, R)
        depth = S.disp_to_depth(disp, rect)
        now = time.time(); fps = 0.8 * fps + 0.2 / max(now - t0, 1e-3); t0 = now

        view = np.hstack([L, S.colorize_depth(depth)])
        cv2.putText(view, f"{matcher.name}  {fps:.1f} fps", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("left | depth (m)", cv2.resize(view, None, fx=0.6, fy=0.6))

        if vis is not None:
            pts, rgb = S.disp_to_points(disp, rect.Q, L, step=3)
            pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64) @ flip.T)
            pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255)
            if first:
                vis.add_geometry(pcd); first = False
            else:
                vis.update_geometry(pcd)
            if not vis.poll_events():
                break
            vis.update_renderer()

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            tag = time.strftime("live_%H%M%S")
            C.CLOUD_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(C.CLOUD_DIR / f"{tag}_depth.png"), view)
            pts, rgb = S.disp_to_points(disp, rect.Q, L)
            S.save_ply(C.CLOUD_DIR / f"{tag}.ply", pts, rgb)
            S.save_pcd(C.CLOUD_DIR / f"{tag}.pcd", pts, rgb)
            print(f"已保存 {tag}")
    cap.release()
    cv2.destroyAllWindows()
    if vis is not None:
        vis.destroy_window()


if __name__ == "__main__":
    main()
