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
from stereo_core import open_camera, split_frame, next_index, BoardDetector, Fps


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
    det = BoardDetector() if args.mode in ("calib", "mono") else None   # 棋盘检测放后台线程，预览不卡
    fps = Fps()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("读取失败"); break
        left, right = split_frame(frame)
        fl = fr = True
        show = cv2.resize(frame, (C.FRAME_W // 2, C.FRAME_H // 2), interpolation=cv2.INTER_AREA)  # 只画缩小的预览
        if det:
            det.push(left, right)
            cl, cr = det.result()
            fl, fr = cl is not None, cr is not None
            for c, dx in ((cl, 0), (cr, C.IMG_W)):
                if c is not None:
                    cv2.drawChessboardCorners(show, pattern, ((c + [dx, 0]) / 2).astype(np.float32), True)
        found = (fl or fr) if args.mode == "mono" else (fl and fr)
        cnt = f"L:{nL} R:{nR}" if args.mode == "mono" else f"saved:{idx}"
        tip = f"{args.mode} {fps.tick():.0f}fps {cnt} " + ("OK - SPACE" if found else "board not found")
        cv2.putText(show, tip, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("stereo (L | R)", show)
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
            if not (cv2.imwrite(str(dirs[0] / f"left_{idx:03d}.png"), left) and cv2.imwrite(str(dirs[0] / f"right_{idx:03d}.png"), right)):
                raise RuntimeError("保存失败")
            print(f"已保存 left_{idx:03d}.png / right_{idx:03d}.png")
            idx += 1
    if det:
        det.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
