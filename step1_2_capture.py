"""Step 1-2：采集双目图像并切分成左右两张图。

用法：
  python step1_2_capture.py calib      # 采集标定图 → data/calib（左右都检测到棋盘才保存）
  python step1_2_capture.py scene      # 采集重建/测量场景 → data/scene
  可选：--cam 1（摄像头编号）
按键：空格 保存当前左右图，q 退出。
"""
import argparse

import cv2
import numpy as np

import config as C
from stereo_core import open_camera, split_frame, next_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calib", "scene"])
    ap.add_argument("--cam", type=int, default=C.CAM_INDEX)
    args = ap.parse_args()

    out = C.CALIB_IMG_DIR if args.mode == "calib" else C.SCENE_DIR
    out.mkdir(parents=True, exist_ok=True)
    idx = next_index(out)
    pattern = (C.BOARD_COLS, C.BOARD_ROWS)
    cap = open_camera(args.cam)
    print(f"保存到 {out}，空格保存，q 退出")
    if args.mode == "calib":
        print("标定建议：20~30 对；棋盘放在支架上保持静止（卷帘快门，晃动会让误差变大）；"
              "覆盖画面四角和中心，距离 0.4~1.2 m，左右/上下倾斜 15~30°")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("读取失败"); break
        left, right = split_frame(frame)
        vl, vr = left.copy(), right.copy()
        found = True
        if args.mode == "calib":
            flags = cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH
            fl, cl = cv2.findChessboardCorners(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), pattern, flags)
            fr, cr = cv2.findChessboardCorners(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), pattern, flags)
            found = fl and fr
            if fl:
                cv2.drawChessboardCorners(vl, pattern, cl, fl)
            if fr:
                cv2.drawChessboardCorners(vr, pattern, cr, fr)
        show = np.hstack([vl, vr])
        tip = f"{args.mode}  saved:{idx}  " + ("OK - SPACE to save" if found else "board not found")
        cv2.putText(show, tip, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("stereo (L | R)", cv2.resize(show, None, fx=0.5, fy=0.5))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and found:
            cv2.imwrite(str(out / f"left_{idx:03d}.png"), left)
            cv2.imwrite(str(out / f"right_{idx:03d}.png"), right)
            print(f"已保存 left_{idx:03d}.png / right_{idx:03d}.png")
            idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
