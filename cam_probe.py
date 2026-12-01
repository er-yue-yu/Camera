"""相机帧率诊断：逐个试 取图后端 × 分辨率 × 格式，实测每秒能读多少帧。

用法：python cam_probe.py [--cam 1]
看输出里 2560x720 那几行哪个 fps 最高，把对应的后端写进 config.py 的 CAM_BACKEND。
"""
import argparse
import sys
import time

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--cam", type=int, default=1)
ap.add_argument("--frames", type=int, default=40)
a = ap.parse_args()

backends = [("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF)] if sys.platform.startswith("win") else [("any", cv2.CAP_ANY)]
sizes = [(2560, 720), (1280, 480)]
fmts = ["MJPG", "YUY2", None]


def fourcc_str(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00") or "?"


print(f"{'后端':6} {'请求':10} {'格式':6} -> {'实际分辨率':10} {'实际格式':6} {'实测fps':>7}")
for bname, api in backends:
    for w, h in sizes:
        for f in fmts:
            cap = cv2.VideoCapture(a.cam, api)
            if not cap.isOpened():
                print(f"{bname:6} 打不开相机 {a.cam}"); break
            if f:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*f))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            if f:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*f))
            cap.set(cv2.CAP_PROP_FPS, 30)
            for _ in range(5):          # 预热
                cap.read()
            t, n = time.time(), 0
            for _ in range(a.frames):
                ok, fr = cap.read()
                n += ok
            fps = n / (time.time() - t)
            rw, rh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"{bname:6} {w}x{h:<5} {str(f):6} -> {rw}x{rh:<6} {fourcc_str(cap):6} {fps:7.1f}")
            cap.release()
print("把 2560x720 下最快的那一行的后端写进 config.py 的 CAM_BACKEND；全都只有个位数，就换 USB 3.0 口（蓝色）再试。")
