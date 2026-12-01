"""Step 4（下）：双目立体匹配，生成视差图。传统方法 SGBM 与深度学习 RAFT-Stereo 各实现一种，并对比。

用法：
  python step5_disparity.py                 # 两种方法都跑，并输出对比图
  python step5_disparity.py --method raft   # 只跑 RAFT-Stereo（sgbm / raft / realtime / eth3d）
  可选：--scale 0.5（RAFT 先缩小再推理，更快、更省显存）
输出：output/disparity/<编号>_<方法>.npy（float32 视差，单位像素）、_color.png、<编号>_compare.png
"""
import argparse

import cv2
import numpy as np

import config as C
from stereo_core import make_matcher, timed, colorize_disp, list_pairs


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="both", help="sgbm / raft / realtime / eth3d / both")
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()

    methods = ["sgbm", "raft"] if a.method == "both" else [a.method]
    matchers = {m: make_matcher(m) if m == "sgbm" else make_matcher(m, scale=a.scale) for m in methods}
    C.DISP_DIR.mkdir(parents=True, exist_ok=True)
    pairs = list_pairs(C.RECT_DIR)
    if not pairs:
        raise RuntimeError("output/rectified 里没有校正图，先运行 step4_rectify.py")

    L0, R0 = cv2.imread(str(pairs[0][0])), cv2.imread(str(pairs[0][1]))
    for m, matcher in matchers.items():
        if m != "sgbm":
            matcher(L0, R0)  # 预热一次，避免第一帧把 CUDA 初始化时间算进去

    for lf, rf in pairs:
        n = lf.stem.split("_")[-1]
        L, R = cv2.imread(str(lf)), cv2.imread(str(rf))
        tiles, vmax = [label(L, "left (rectified)")], None
        results = {}
        for m, matcher in matchers.items():
            disp, dt = timed(matcher, L, R)
            results[m] = (disp, dt)
            vmax = max(vmax or 0, float(np.percentile(disp[disp > 0], 99)) if (disp > 0).any() else 1)
        for m, (disp, dt) in results.items():
            np.save(C.DISP_DIR / f"{n}_{m}.npy", disp.astype(np.float32))
            col = colorize_disp(disp, vmax)
            cv2.imwrite(str(C.DISP_DIR / f"{n}_{m}_color.png"), col)
            valid = 100.0 * np.count_nonzero(disp) / disp.size
            name = matchers[m].name
            print(f"{n} {name}: 用时 {dt*1000:.0f} ms，有效像素 {valid:.1f}%")
            tiles.append(label(col, f"{name}  {dt*1000:.0f} ms  valid {valid:.0f}%"))
        if len(tiles) > 2:
            cv2.imwrite(str(C.DISP_DIR / f"{n}_compare.png"), np.hstack(tiles))
    print(f"视差结果在 {C.DISP_DIR}")


if __name__ == "__main__":
    main()
