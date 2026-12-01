"""Step 3：相机标定——先标左右相机内参（单目），再固定内参标外参（双目）。

用法：python step3_calibrate.py [--images data/calib] [--drop 1.0]
      python step3_calibrate.py --import 旧图文件夹    # 导入以前拍的标定图（先逐张检查，合格的才用）
        支持两种格式：left_xxx / right_xxx 分开的图对，或 2560×720 左右并排的整帧
输出：calib/stereo_calibration.xml（内参、畸变、R、T、E、F、R1、R2、P1、P2、Q）
      calib/rectify_check.png（校正效果图）、calib/calib_report.txt（每对图误差）
判断标准：双目 RMS < 0.5 px 很好，< 1.0 px 可用；基线应接近 60~61 mm。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config as C
from stereo_core import list_pairs, save_calib, draw_epilines, Rectifier, next_index

CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)


def detect(gray):
    pattern = (C.BOARD_COLS, C.BOARD_ROWS)
    ok, c = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE |
                                        cv2.CALIB_CB_ACCURACY)
    if not ok:
        ok, c = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(gray, c, (7, 7), (-1, -1), CRIT)
    return c if ok else None


def sharpness(gray, corners):
    """棋盘区域的清晰度（拉普拉斯方差），太低说明拍糊了。"""
    x, y, w, h = cv2.boundingRect(corners.reshape(-1, 2).astype(np.float32))
    roi = gray[max(0, y):y + h, max(0, x):x + w]
    return float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else 0.0


def check_pair(left, right, min_sharp=50.0):
    """逐张检查导入的图对，返回 (是否合格, 原因)。"""
    if left.shape[1] != C.IMG_W or left.shape[0] != C.IMG_H or left.shape != right.shape:
        return False, f"分辨率 {left.shape[1]}x{left.shape[0]}，应为 {C.IMG_W}x{C.IMG_H}"
    gl, gr = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    cl, cr = detect(gl), detect(gr)
    if cl is None or cr is None:
        return False, "左右没有都检测到完整棋盘（{}×{} 内角点）".format(C.BOARD_COLS, C.BOARD_ROWS)
    sl, sr = sharpness(gl, cl), sharpness(gr, cr)
    if min(sl, sr) < min_sharp:
        return False, f"图像模糊（清晰度 {min(sl, sr):.0f} < {min_sharp:.0f}）"
    return True, f"合格（清晰度 {min(sl, sr):.0f}）"


def import_images(paths, log=print):
    """导入旧标定图：支持 left_/right_ 分开的图对，或左右并排整帧。合格的复制到 data/calib。"""
    paths = [Path(p) for p in paths]
    files = []
    for p in paths:
        files += sorted(x for x in p.rglob("*") if x.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")) if p.is_dir() else [p]
    pairs, used = [], set()
    for f in files:
        if f in used:
            continue
        if f.name.lower().startswith("left"):
            r = next((g for g in files if g.parent == f.parent and g.name.lower() == "right" + f.name[4:].lower()), None)
            if r:
                pairs.append((f.name, cv2.imread(str(f)), cv2.imread(str(r)))); used |= {f, r}
        elif not f.name.lower().startswith("right"):
            img = cv2.imread(str(f))
            if img is not None and img.shape[1] == 2 * C.IMG_W:  # 左右并排整帧
                w = img.shape[1] // 2
                pairs.append((f.name, img[:, :w].copy(), img[:, w:].copy())); used.add(f)
    C.CALIB_IMG_DIR.mkdir(parents=True, exist_ok=True)
    ok_n = 0
    for name, L, R in pairs:
        ok, why = check_pair(L, R)
        log(f"{'✅' if ok else '❌'} {name}：{why}")
        if ok:
            i = next_index(C.CALIB_IMG_DIR)
            cv2.imwrite(str(C.CALIB_IMG_DIR / f"left_{i:03d}.png"), L)
            cv2.imwrite(str(C.CALIB_IMG_DIR / f"right_{i:03d}.png"), R)
            ok_n += 1
    log(f"导入完成：{ok_n}/{len(pairs)} 对合格，已放入 {C.CALIB_IMG_DIR}")
    return ok_n, len(pairs)


def coverage(pts_list, size, grid=3):
    """棋盘角点覆盖了画面 3×3 九宫格中的几格（覆盖越全，畸变估计越准）。"""
    hit = np.zeros((grid, grid), bool)
    for p in pts_list:
        for x, y in p.reshape(-1, 2):
            hit[min(grid - 1, int(y / size[1] * grid)), min(grid - 1, int(x / size[0] * grid))] = True
    return int(hit.sum())


def verdict(rms, base_mm, cov, n):
    """综合判断标定是否合格。"""
    items = [
        ("双目 RMS", rms < 1.0, f"{rms:.3f} px（<0.5 很好，<1.0 合格）"),
        ("基线", 55 <= base_mm <= 67, f"{base_mm:.2f} mm（该相机标称约 61 mm）"),
        ("画面覆盖", cov >= 7, f"{cov}/9 格（至少 7 格）"),
        ("有效图对", n >= 12, f"{n} 对（至少 12 对）"),
    ]
    ok = all(i[1] for i in items)
    lines = [f"{'✅' if good else '❌'} {name}：{txt}" for name, good, txt in items]
    level = "优秀" if ok and rms < 0.5 else "合格" if ok else "不合格，建议补拍或删掉误差大的图后重标"
    return ok, [f"标定结论：{level}"] + lines


def per_view_rms(obj, pts, rvecs, tvecs, K, D):
    out = []
    for o, p, r, t in zip(obj, pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, D)
        out.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - proj.reshape(-1, 2)) ** 2, axis=1)))))
    return np.array(out)


def calibrate(images=C.CALIB_IMG_DIR, drop=1.0, log=print):
    pairs = list_pairs(images)
    if not pairs:
        raise RuntimeError(f"{images} 里没有 left_xxx / right_xxx 图对，先运行 step1_2_capture.py calib")
    objp = np.zeros((C.BOARD_COLS * C.BOARD_ROWS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:C.BOARD_COLS, 0:C.BOARD_ROWS].T.reshape(-1, 2) * (C.SQUARE_MM / 1000.0)  # 米

    obj, pl, pr, names, size = [], [], [], [], None
    for lf, rf in pairs:
        gl = cv2.imread(str(lf), cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(str(rf), cv2.IMREAD_GRAYSCALE)
        size = gl.shape[::-1]
        cl, cr = detect(gl), detect(gr)
        if cl is None or cr is None:
            log(f"跳过 {lf.name}：棋盘不完整")
            continue
        obj.append(objp); pl.append(cl.astype(np.float32)); pr.append(cr.astype(np.float32)); names.append(lf.name)
    log(f"有效图对 {len(obj)}/{len(pairs)}，单目分辨率 {size}")
    if len(obj) < 8:
        raise RuntimeError("有效图对太少，至少 8 对，建议 20~30 对")

    def run(idx):
        o = [obj[i] for i in idx]; a = [pl[i] for i in idx]; b = [pr[i] for i in idx]
        # ① 单目标定：左右相机分别求内参 K 和畸变 D
        rl, K1, D1, rv1, tv1 = cv2.calibrateCamera(o, a, size, None, None, criteria=CRIT)
        rr, K2, D2, rv2, tv2 = cv2.calibrateCamera(o, b, size, None, None, criteria=CRIT)
        # ② 双目标定：固定内参，只求两相机之间的 R、T（以及 E、F）
        rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(o, a, b, K1, D1, K2, D2, size,
                                                              criteria=CRIT, flags=cv2.CALIB_FIX_INTRINSIC)
        # 每对图的双目误差：左相机位姿经 R、T 换到右相机后再投影，左右一起算 RMS
        rv2s, tv2s = [], []
        for r, t in zip(rv1, tv1):
            Rl = cv2.Rodrigues(r)[0]
            rv2s.append(cv2.Rodrigues(R @ Rl)[0]); tv2s.append(R @ t + T)
        err = np.sqrt((per_view_rms(o, a, rv1, tv1, K1, D1) ** 2 + per_view_rms(o, b, rv2s, tv2s, K2, D2) ** 2) / 2)
        return dict(rl=rl, rr=rr, rms=rms, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F, err=err)

    idx = list(range(len(obj)))
    res = run(idx)
    for _ in range(3):  # 反复剔除误差大的图对
        bad = [i for i, e in zip(idx, res["err"]) if e > drop]
        if not bad or len(idx) - len(bad) < 8:
            break
        log("剔除误差大的图对：" + ", ".join(f"{names[i]}({e:.2f}px)" for i, e in zip(idx, res["err"]) if e > drop))
        idx = [i for i in idx if i not in bad]
        res = run(idx)

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(res["K1"], res["D1"], res["K2"], res["D2"], size,
                                                      res["R"], res["T"], flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    calib = {
        "rms_reprojection_error": res["rms"], "image_width": size[0], "image_height": size[1],
        "left_camera_matrix": res["K1"], "left_distortion_coefficients": res["D1"],
        "right_camera_matrix": res["K2"], "right_distortion_coefficients": res["D2"],
        "rotation_matrix": res["R"], "translation_vector": res["T"],
        "essential_matrix": res["E"], "fundamental_matrix": res["F"],
        "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q,
        "validPixROI1": np.array(roi1), "validPixROI2": np.array(roi2),
    }
    save_calib(C.CALIB_FILE, calib)

    base = float(np.linalg.norm(res["T"])) * 1000
    ok, vlines = verdict(res["rms"], base, coverage([pl[i] for i in idx], size), len(idx))
    lines = vlines + [
        f"使用图对：{len(idx)}/{len(pairs)}",
        f"左相机单目 RMS：{res['rl']:.3f} px，右相机单目 RMS：{res['rr']:.3f} px",
        f"双目 RMS：{res['rms']:.3f} px（{'很好' if res['rms'] < 0.5 else '可用' if res['rms'] < 1.0 else '偏大，建议重拍'}）",
        f"基线 |T|：{base:.2f} mm（参考 60~61 mm）",
        f"左 fx={res['K1'][0,0]:.1f} fy={res['K1'][1,1]:.1f} cx={res['K1'][0,2]:.1f} cy={res['K1'][1,2]:.1f}",
        f"右 fx={res['K2'][0,0]:.1f} fy={res['K2'][1,1]:.1f} cx={res['K2'][0,2]:.1f} cy={res['K2'][1,2]:.1f}",
        f"校正后焦距 f={Q[2,3]:.1f} px",
        "", "每对图误差（px）：",
    ] + [f"  {names[i]}: {e:.3f}" for i, e in zip(idx, res["err"])]
    report = C.CALIB_FILE.parent / "calib_report.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    for s in lines[:len(vlines) + 7]:
        log(s)

    # 校正效果图：左右同一特征应落在同一条绿线上
    lf, rf = pairs[[p[0].name for p in pairs].index(names[idx[0]])]
    rect = Rectifier({**calib, "image_size": size})
    Lr, Rr = rect(cv2.imread(str(lf)), cv2.imread(str(rf)))
    cv2.imwrite(str(C.CALIB_FILE.parent / "rectify_check.png"), draw_epilines(Lr, Rr))
    log(f"已保存 {C.CALIB_FILE}")
    return calib, lines[:len(vlines) + 7]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(C.CALIB_IMG_DIR))
    ap.add_argument("--drop", type=float, default=1.0, help="单对误差超过该值（px）就剔除后重标")
    ap.add_argument("--import", dest="imp", nargs="+", help="先导入这些文件夹/图片里的旧标定图")
    a = ap.parse_args()
    if a.imp:
        import_images(a.imp)
    calibrate(Path(a.images), a.drop)
