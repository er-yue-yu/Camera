"""Step 1-2：采集双目图像并切分成左右两张图。

用法：
  python step1_2_capture.py mono       # 单目标定图 → data/mono_left、data/mono_right（只标内参用）
  python step1_2_capture.py calib      # 双目标定图 → data/calib（左右都检测到棋盘才保存）
  python step1_2_capture.py scene      # 重建/测量场景 → data/scene
  可选：--cam 1（摄像头编号）
按键：空格 保存；q 退出。mono 模式下空格保存检测到棋盘的那一侧（两侧都有就都存），
      l 只存左、r 只存右。
单目拍法：棋盘只需出现在一个相机里，尽量推到该相机画面的四角和边缘，这是双目图拍不到的地方。
"""
import argparse

import cv2
import numpy as np

import config as C
from stereo_core import open_camera, split_frame, next_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mono", "calib", "scene"])
    ap.add_argument("--cam", type=int, default=C.CAM_INDEX)
    args = ap.parse_args()

    dirs = {"calib": [C.CALIB_IMG_DIR], "scene": [C.SCENE_DIR], "mono": [C.MONO_LEFT_DIR, C.MONO_RIGHT_DIR]}[args.mode]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    pattern = (C.BOARD_COLS, C.BOARD_ROWS)
    cap = open_camera(args.cam)
    print("保存到 " + "、".join(str(d) for d in dirs) + "，空格保存，q 退出")
    if args.mode == "mono":
        print("单目建议：左右各 15~25 张；棋盘放稳，重点覆盖该相机画面的四角和边缘，距离 0.3~1.2 m，倾斜 15~30°；l 只存左、r 只存右")
    elif args.mode == "calib":
        print("双目建议：15~30 对；棋盘放在支架上保持静止（卷帘快门，晃动会让误差变大）；"
              "两个相机都要看到完整棋盘，覆盖不同远近和倾斜")

    nL = next_index(C.MONO_LEFT_DIR, "left") if args.mode == "mono" else 0
    nR = next_index(C.MONO_RIGHT_DIR, "right") if args.mode == "mono" else 0
    idx = next_index(dirs[0]) if args.mode != "mono" else 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("读取失败"); break
        left, right = split_frame(frame)
        vl, vr = left.copy(), right.copy()
        fl = fr = True
        if args.mode in ("calib", "mono"):
            flags = cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH
            fl, cl = cv2.findChessboardCorners(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), pattern, flags)
            fr, cr = cv2.findChessboardCorners(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), pattern, flags)
            if fl:
                cv2.drawChessboardCorners(vl, pattern, cl, fl)
            if fr:
                cv2.drawChessboardCorners(vr, pattern, cr, fr)
        found = (fl or fr) if args.mode == "mono" else (fl and fr)
        show = np.hstack([vl, vr])
        cnt = f"L:{nL} R:{nR}" if args.mode == "mono" else f"saved:{idx}"
        tip = f"{args.mode}  {cnt}  " + ("OK - SPACE to save" if found else "board not found")
        cv2.putText(show, tip, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("stereo (L | R)", cv2.resize(show, None, fx=0.5, fy=0.5))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if args.mode == "mono" and key in (ord(" "), ord("l"), ord("r")):
            if fl and key in (ord(" "), ord("l")):
                cv2.imwrite(str(C.MONO_LEFT_DIR / f"left_{nL:03d}.png"), left)
                print(f"已保存单目左 left_{nL:03d}.png"); nL += 1
            if fr and key in (ord(" "), ord("r")):
                cv2.imwrite(str(C.MONO_RIGHT_DIR / f"right_{nR:03d}.png"), right)
                print(f"已保存单目右 right_{nR:03d}.png"); nR += 1
        elif key == ord(" ") and found:
            cv2.imwrite(str(dirs[0] / f"left_{idx:03d}.png"), left)
            cv2.imwrite(str(dirs[0] / f"right_{idx:03d}.png"), right)
            print(f"已保存 left_{idx:03d}.png / right_{idx:03d}.png")
            idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
