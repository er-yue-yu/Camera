"""Step 3：相机标定——先单目标左右相机内参，再固定内参双目标外参。

数据来源：
  data/mono_left/left_xxx.png    左相机单目图（只用于左内参，棋盘可以推到画面边角）
  data/mono_right/right_xxx.png  右相机单目图（只用于右内参）
  data/calib/left_xxx + right_xxx 双目图对（左右图也会加入各自的内参计算，并用于外参）
  没有单目图时，内参只用双目图对的左右图。

用法：python step3_calibrate.py [--drop 1.0]
      python step3_calibrate.py --import 旧图文件夹    # 导入以前拍的标定图（逐张检查，合格才用）
        能配对的 left_xxx / right_xxx、2560×720 左右并排整帧 → 双目图对；
        单独的 left_xxx 或 right_xxx（如老师示例的 left_mono、right_mono 文件夹）→ 单目图；
        双目图里只有一侧拍全棋盘的，那一侧也转为单目图。
输出：calib/stereo_calibration.xml（内参、畸变、R、T、E、F、R1、R2、P1、P2、Q）
      calib/rectify_check.png（校正效果图）、calib/calib_report.txt（结论与每张图误差）
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config as C
from stereo_core import list_pairs, save_calib, draw_epilines, Rectifier, next_index

CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


def detect(gray):
    pattern = (C.BOARD_COLS, C.BOARD_ROWS)
    ok, c = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE |
                                        cv2.CALIB_CB_ACCURACY)
    if not ok:
        ok, c = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(gray, c, (7, 7), (-1, -1), CRIT)
    return canon(c.astype(np.float32)) if ok else None


def canon(c):
    """统一角点顺序。8×5 棋盘旋转 180° 后和自己重合，OpenCV 有时从左上角数起、有时从右下角数起；
    单目标定不受影响（相当于棋盘转了半圈），但同一对图里左右顺序不一致时，双目 RMS 会变成几十像素、
    基线也会算错。这里规定“第一个角点 → 最后一个角点”朝右（竖直时朝下）。"""
    p = c.reshape(-1, 2)
    d = p[-1] - p[0]
    if d[0] < 0 or (abs(d[0]) < 1e-6 and d[1] < 0):
        c = c[::-1].copy()
    return c


def align(cl, cr):
    """让右图角点顺序和左图一致（两台相机看棋盘的方向几乎相同）。返回 (右图角点, 是否翻转)。"""
    dl = cl.reshape(-1, 2)[-1] - cl.reshape(-1, 2)[0]
    dr = cr.reshape(-1, 2)[-1] - cr.reshape(-1, 2)[0]
    if float(dl @ dr) < 0:
        return cr[::-1].copy(), True
    return cr, False


def sharpness(gray, corners):
    """棋盘区域的清晰度（拉普拉斯方差），太低说明拍糊了。"""
    x, y, w, h = cv2.boundingRect(corners.reshape(-1, 2).astype(np.float32))
    roi = gray[max(0, y):y + h, max(0, x):x + w]
    return float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else 0.0


def check_single(img, min_sharp=50.0):
    """检查一张单目图：分辨率、棋盘是否完整、是否清晰。返回 (是否合格, 原因)。"""
    if img is None:
        return False, "读不出图片"
    if img.shape[1] != C.IMG_W or img.shape[0] != C.IMG_H:
        return False, f"分辨率 {img.shape[1]}x{img.shape[0]}，应为 {C.IMG_W}x{C.IMG_H}"
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    c = detect(g)
    if c is None:
        return False, f"没有检测到完整棋盘（{C.BOARD_COLS}×{C.BOARD_ROWS} 内角点）"
    s = sharpness(g, c)
    if s < min_sharp:
        return False, f"图像模糊（清晰度 {s:.0f} < {min_sharp:.0f}）"
    return True, f"合格（清晰度 {s:.0f}）"


def check_pair(left, right):
    okl, wl = check_single(left)
    okr, wr = check_single(right)
    return okl and okr, f"左：{wl}；右：{wr}"


def import_images(paths, log=print):
    """导入旧标定图。合格双目图对 → data/calib；单目图 → data/mono_left / data/mono_right。"""
    files = []
    for p in map(Path, paths):
        files += sorted(x for x in p.rglob("*") if x.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    pairs, singles, used = [], [], set()
    for f in files:
        if f in used:
            continue
        low = f.name.lower()
        if low.startswith("left"):
            r = next((g for g in files if g.parent == f.parent and g.name.lower() == "right" + low[4:]), None)
            if r:
                pairs.append((f.name, cv2.imread(str(f)), cv2.imread(str(r)))); used |= {f, r}
            else:
                singles.append(("left", f.name, cv2.imread(str(f)))); used.add(f)
        elif low.startswith("right"):
            singles.append(("right", f.name, cv2.imread(str(f)))); used.add(f)
        else:
            img = cv2.imread(str(f))
            if img is not None and img.shape[1] == 2 * C.IMG_W:  # 左右并排整帧
                w = img.shape[1] // 2
                pairs.append((f.name, img[:, :w].copy(), img[:, w:].copy())); used.add(f)
            else:
                log(f"❌ {f.name}：文件名不是 left_/right_ 开头，也不是 {2 * C.IMG_W}×{C.IMG_H} 整帧，跳过")

    for d in (C.CALIB_IMG_DIR, C.MONO_LEFT_DIR, C.MONO_RIGHT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    def save_mono(side, img):
        d = C.MONO_LEFT_DIR if side == "left" else C.MONO_RIGHT_DIR
        cv2.imwrite(str(d / f"{side}_{next_index(d, side):03d}.png"), img)

    n_pair = n_mono = 0
    for name, L, R in pairs:
        okl, wl = check_single(L)
        okr, wr = check_single(R)
        if okl and okr:
            i = next_index(C.CALIB_IMG_DIR)
            cv2.imwrite(str(C.CALIB_IMG_DIR / f"left_{i:03d}.png"), L)
            cv2.imwrite(str(C.CALIB_IMG_DIR / f"right_{i:03d}.png"), R)
            n_pair += 1
            log(f"✅ {name}：双目图对合格")
        elif okl or okr:
            side, img = ("left", L) if okl else ("right", R)
            save_mono(side, img); n_mono += 1
            log(f"⚠️ {name}：只有{'左' if okl else '右'}图合格，转为单目图（{wr if okl else wl}）")
        else:
            log(f"❌ {name}：左：{wl}；右：{wr}")
    for side, name, img in singles:
        ok, why = check_single(img)
        log(f"{'✅' if ok else '❌'} {name}（单目{'左' if side == 'left' else '右'}）：{why}")
        if ok:
            save_mono(side, img); n_mono += 1
    log(f"导入完成：双目图对 {n_pair}/{len(pairs)} 对合格，单目图 {n_mono} 张")
    return n_pair, len(pairs), n_mono


def coverage(pts_list, size, grid=3):
    """棋盘角点覆盖了画面 3×3 九宫格中的几格（覆盖越全，畸变估计越准）。"""
    hit = np.zeros((grid, grid), bool)
    for p in pts_list:
        for x, y in p.reshape(-1, 2):
            hit[min(grid - 1, max(0, int(y / size[1] * grid))), min(grid - 1, max(0, int(x / size[0] * grid)))] = True
    return int(hit.sum())


def verdict(rl, rr, rms, base_mm, cov_l, cov_r, n):
    """综合判断标定是否合格。"""
    items = [
        ("左相机内参 RMS", rl < 1.0, f"{rl:.3f} px（<1.0 合格）"),
        ("右相机内参 RMS", rr < 1.0, f"{rr:.3f} px（<1.0 合格）"),
        ("双目 RMS", rms < 1.0, f"{rms:.3f} px（<0.5 很好，<1.0 合格）"),
        ("基线", 55 <= base_mm <= 67, f"{base_mm:.2f} mm（该相机标称约 61 mm）"),
        ("画面覆盖", min(cov_l, cov_r) >= 7, f"左 {cov_l}/9 格、右 {cov_r}/9 格（各至少 7 格）"),
        ("有效双目图对", n >= 10, f"{n} 对（至少 10 对）"),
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


def load_mono(folder, prefix, size, log):
    """读单目图并检测角点，返回 [(名字, 角点)]。"""
    out = []
    for f in sorted(Path(folder).glob(f"{prefix}_*.*")):
        if f.suffix.lower() not in IMG_EXT:
            continue
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if g is None or (size and g.shape[::-1] != size):
            log(f"跳过单目 {f.name}：分辨率不对"); continue
        c = detect(g)
        if c is None:
            log(f"跳过单目 {f.name}：棋盘不完整"); continue
        out.append((f"{folder.name}/{f.name}", c))
    return out


def mono_calib(views, objp, size, drop, label, log):
    """① 单目标定：用该相机的全部视图求内参 K 和畸变 D，反复剔除误差大的视图。"""
    keep = list(range(len(views)))
    for it in range(4):
        o = [objp] * len(keep)
        p = [views[i][1] for i in keep]
        rms, K, D, rv, tv = cv2.calibrateCamera(o, p, size, None, None, criteria=CRIT)
        err = per_view_rms(o, p, rv, tv, K, D)
        # 每轮最多剔除最差的 15%，总共至少保留 60%（真实图像卷帘快门误差偏大，一刀切会把大部分图都删掉）
        order = sorted(zip(err, keep), reverse=True)
        bad = [k for e, k in order[:max(1, int(len(keep) * 0.15))] if e > drop]
        if it == 3 or not bad or len(keep) - len(bad) < max(8, int(len(views) * 0.6)):
            break
        log(f"{label}剔除：" + ", ".join(f"{views[k][0]}({e:.2f}px)" for e, k in order if k in bad))
        keep = [k for k in keep if k not in bad]
    return dict(rms=rms, K=K, D=D, keep=keep, err=err)


def calibrate(images=C.CALIB_IMG_DIR, drop=1.0, log=print):
    pairs = list_pairs(images)
    objp = np.zeros((C.BOARD_COLS * C.BOARD_ROWS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:C.BOARD_COLS, 0:C.BOARD_ROWS].T.reshape(-1, 2) * (C.SQUARE_MM / 1000.0)  # 米

    # 双目图对：左右都检测到才参与外参；只有一侧检测到的那一侧仍可用于该侧内参
    size = None
    stereo, extra_l, extra_r = [], [], []
    for lf, rf in pairs:
        gl = cv2.imread(str(lf), cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(str(rf), cv2.IMREAD_GRAYSCALE)
        size = size or gl.shape[::-1]
        cl, cr = detect(gl), detect(gr)
        if cl is not None and cr is not None:
            cr, flipped = align(cl, cr)
            if flipped:
                log(f"{lf.name}：右图角点顺序和左图相反，已自动对齐")
            stereo.append((lf.name, cl, cr, (lf, rf)))
        else:
            log(f"{lf.name}：左右没有都拍全棋盘，不参与外参")
            if cl is not None:
                extra_l.append((f"calib/{lf.name}", cl))
            if cr is not None:
                extra_r.append((f"calib/{rf.name}", cr))
    size = size or (C.IMG_W, C.IMG_H)
    mono_l = load_mono(C.MONO_LEFT_DIR, "left", size, log)
    mono_r = load_mono(C.MONO_RIGHT_DIR, "right", size, log)
    log(f"双目图对 {len(stereo)}/{len(pairs)} 对有效；单目图 左 {len(mono_l)} 张、右 {len(mono_r)} 张；分辨率 {size}")
    if len(stereo) < 6:
        raise RuntimeError("有效双目图对太少（至少 6 对，建议 15~30 对），先运行 step1_2_capture.py calib")

    # ① 单目标定（内参）：单目图 + 双目图对中该侧的图
    views_l = mono_l + extra_l + [(f"calib/{n}", cl) for n, cl, _, _ in stereo]
    views_r = mono_r + extra_r + [(f"calib/{p[1].name}", cr) for n, _, cr, p in stereo]
    if len(views_l) < 8 or len(views_r) < 8:
        raise RuntimeError("内参图太少，左右各至少 8 张")
    ml = mono_calib(views_l, objp, size, drop, "左相机内参", log)
    mr = mono_calib(views_r, objp, size, drop, "右相机内参", log)
    K1, D1, K2, D2 = ml["K"], ml["D"], mr["K"], mr["D"]

    # ② 双目标定（外参）：固定内参，只求两相机之间的 R、T（以及 E、F）
    idx = list(range(len(stereo)))
    for it in range(4):
        o = [objp] * len(idx)
        a = [stereo[i][1] for i in idx]; b = [stereo[i][2] for i in idx]
        rms, _, _, _, _, R, T, E, F, _, _, pv = cv2.stereoCalibrateExtended(
            o, a, b, K1, D1, K2, D2, size, np.eye(3), np.zeros((3, 1)),
            flags=cv2.CALIB_FIX_INTRINSIC, criteria=CRIT)
        err = np.sqrt(np.mean(np.asarray(pv).reshape(-1, 2) ** 2, axis=1))
        bad = [i for i, e in zip(idx, err) if e > drop]
        if it == 3 or not bad or len(idx) - len(bad) < 6:
            break
        log("双目剔除误差大的图对：" + ", ".join(f"{stereo[i][0]}({e:.2f}px)" for i, e in zip(idx, err) if e > drop))
        idx = [i for i in idx if i not in bad]

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, size, R, T,
                                                      flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    calib = {
        "rms_reprojection_error": rms, "image_width": size[0], "image_height": size[1],
        "left_camera_matrix": K1, "left_distortion_coefficients": D1,
        "right_camera_matrix": K2, "right_distortion_coefficients": D2,
        "rotation_matrix": R, "translation_vector": T,
        "essential_matrix": E, "fundamental_matrix": F,
        "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q,
        "validPixROI1": np.array(roi1), "validPixROI2": np.array(roi2),
    }
    save_calib(C.CALIB_FILE, calib)

    base = float(np.linalg.norm(T)) * 1000
    cov_l = coverage([views_l[k][1] for k in ml["keep"]], size)
    cov_r = coverage([views_r[k][1] for k in mr["keep"]], size)
    ok, vlines = verdict(ml["rms"], mr["rms"], rms, base, cov_l, cov_r, len(idx))
    head = vlines + [
        f"内参用图：左 {len(ml['keep'])}/{len(views_l)} 张（单目 {len(mono_l)}），"
        f"右 {len(mr['keep'])}/{len(views_r)} 张（单目 {len(mono_r)}）",
        f"外参用图对：{len(idx)}/{len(pairs)}",
        f"基线 |T|：{base:.2f} mm；校正后焦距 f={Q[2, 3]:.1f} px",
    ]
    lines = head + [
        f"左 fx={K1[0, 0]:.1f} fy={K1[1, 1]:.1f} cx={K1[0, 2]:.1f} cy={K1[1, 2]:.1f}",
        f"右 fx={K2[0, 0]:.1f} fy={K2[1, 1]:.1f} cx={K2[0, 2]:.1f} cy={K2[1, 2]:.1f}",
        "", "左相机内参每张误差（px）：",
    ] + [f"  {views_l[k][0]}: {e:.3f}" for k, e in zip(ml["keep"], ml["err"])] + [
        "", "右相机内参每张误差（px）：",
    ] + [f"  {views_r[k][0]}: {e:.3f}" for k, e in zip(mr["keep"], mr["err"])] + [
        "", "双目每对误差（px）：",
    ] + [f"  {stereo[i][0]}: {e:.3f}" for i, e in zip(idx, err)]
    report = C.CALIB_FILE.parent / "calib_report.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    for s in head:
        log(s)

    # 校正效果图：左右同一特征应落在同一条绿线上
    lf, rf = stereo[idx[0]][3]
    rect = Rectifier({**calib, "image_size": size})
    Lr, Rr = rect(cv2.imread(str(lf)), cv2.imread(str(rf)))
    cv2.imwrite(str(C.CALIB_FILE.parent / "rectify_check.png"), draw_epilines(Lr, Rr))
    log(f"已保存 {C.CALIB_FILE}")
    return calib, head


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(C.CALIB_IMG_DIR))
    ap.add_argument("--drop", type=float, default=1.0, help="单张/单对误差超过该值（px）就剔除后重标")
    ap.add_argument("--import", dest="imp", nargs="+", help="先导入这些文件夹/图片里的旧标定图")
    a = ap.parse_args()
    if a.imp:
        import_images(a.imp)
    calibrate(Path(a.images), a.drop)
