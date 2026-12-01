"""Step 4（上）：极线校正。把 data/scene 里的图对校正后存到 output/rectified。

用法：python step4_rectify.py [--src data/scene]
同时用 SIFT 特征匹配统计校正后左右对应点的行差 |yL - yR|，越接近 0 说明校正越好（写进报告用）。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config as C
from stereo_core import load_calib, Rectifier, list_pairs, draw_epilines


def row_error(left, right, max_pts=500):
    """校正质量：SIFT 匹配点的平均行差（px）。"""
    sift = cv2.SIFT_create(2000)
    kl, dl = sift.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), None)
    kr, dr = sift.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), None)
    if dl is None or dr is None:
        return None
    m = cv2.BFMatcher().knnMatch(dl, dr, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.7 * b.distance][:max_pts]
    if len(good) < 10:
        return None
    dy = np.array([abs(kl[g.queryIdx].pt[1] - kr[g.trainIdx].pt[1]) for g in good])
    dy = dy[dy < 5]  # 去掉误匹配（正确匹配校正后行差应在几个像素内）
    if len(dy) < 10:
        return None
    return float(np.mean(dy)), float(np.median(dy)), len(dy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(C.SCENE_DIR))
    a = ap.parse_args()
    rect = Rectifier(load_calib())
    C.RECT_DIR.mkdir(parents=True, exist_ok=True)
    pairs = list_pairs(a.src)
    if not pairs:
        raise RuntimeError(f"{a.src} 没有图对，先运行 step1_2_capture.py scene")
    for lf, rf in pairs:
        n = lf.stem.split("_")[-1]
        L, R = rect(cv2.imread(str(lf)), cv2.imread(str(rf)))
        cv2.imwrite(str(C.RECT_DIR / f"left_{n}.png"), L)
        cv2.imwrite(str(C.RECT_DIR / f"right_{n}.png"), R)
        cv2.imwrite(str(C.RECT_DIR / f"epilines_{n}.png"), draw_epilines(L, R))
        e = row_error(L, R)
        msg = f"平均行差 {e[0]:.2f} px，中位数 {e[1]:.2f} px（{e[2]} 对匹配点）" if e else "匹配点太少，未统计行差"
        print(f"{n}: {msg}")
    print(f"校正结果在 {C.RECT_DIR}")


if __name__ == "__main__":
    main()
