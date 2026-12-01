"""Step 8：测量精度验证（绝对精度 + 重复精度），结果精确到毫米。

模式：
  python step8_measure.py board  [--method raft] [--n 20]
      用标定棋盘当“已知尺寸物体”（真值：宽 7×29=203 mm，高 4×29=116 mm，对角线）。
      把棋盘放在某个距离，按空格连续测 n 帧；换一个距离再按空格……按 q 结束。
  python step8_measure.py points [--method raft] [--n 20] --true 150.0
      测任意已知尺寸物体：在左图上依次点两个端点（如杯子上下沿），按空格连续测 n 帧。
  python step8_measure.py report
      汇总所有记录 → output/measure/summary.csv、summary.md、误差曲线和重复性图。

指标：
  绝对精度：误差 = 平均测量值 - 真值（mm）与相对误差（%）
  重复精度：同一位置多次测量的标准差 σ（mm）和极差（max-min）
记录文件：output/measure/records.csv（每帧一行，可直接放进实验报告附件）
"""
import argparse
import csv
import time
from datetime import datetime

import cv2
import numpy as np

import config as C
from stereo_core import (open_camera, split_frame, load_calib, Rectifier, make_matcher,
                         board_lengths, sample_disp, pixel_to_3d)

RECORDS = C.MEASURE_DIR / "records.csv"
FIELDS = ["time", "session", "mode", "method", "item", "frame", "depth_m", "measured_mm", "true_mm", "error_mm"]


def append_records(rows):
    C.MEASURE_DIR.mkdir(parents=True, exist_ok=True)
    new = not RECORDS.exists()
    with open(RECORDS, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def measure_board(L, disp, Q):
    r = board_lengths(L, disp, Q)
    if r is None:
        return None
    res, depth, _ = r
    return depth, {k: v for k, v in res.items()}


def measure_points(disp, Q, p1, p2):
    a = pixel_to_3d(*p1, sample_disp(disp, *p1), Q)
    b = pixel_to_3d(*p2, sample_disp(disp, *p2), Q)
    if a is None or b is None:
        return None
    return float((a[2] + b[2]) / 2), float(np.linalg.norm(a - b) * 1000)


def run_session(frames, method, mode, Q, points=None, true_mm=None, log=print):
    """frames: [(L_rect, disp)]，返回记录行列表。"""
    session = datetime.now().strftime("%m%d-%H%M%S")
    rows = []
    for i, (L, disp) in enumerate(frames):
        now = datetime.now().strftime("%H:%M:%S")
        if mode == "board":
            r = measure_board(L, disp, Q)
            if r is None:
                continue
            depth, items = r
            for k, (m, t) in items.items():
                rows.append(dict(time=now, session=session, mode=mode, method=method, item=k, frame=i,
                                 depth_m=f"{depth:.4f}", measured_mm=f"{m:.2f}", true_mm=f"{t:.2f}",
                                 error_mm=f"{m - t:.2f}"))
        else:
            r = measure_points(disp, Q, *points)
            if r is None:
                continue
            depth, m = r
            rows.append(dict(time=now, session=session, mode=mode, method=method, item="length", frame=i,
                             depth_m=f"{depth:.4f}", measured_mm=f"{m:.2f}",
                             true_mm=f"{true_mm:.2f}" if true_mm else "",
                             error_mm=f"{m - true_mm:.2f}" if true_mm else ""))
    append_records(rows)
    for item in sorted({r["item"] for r in rows}):
        v = np.array([float(r["measured_mm"]) for r in rows if r["item"] == item])
        t = next(r["true_mm"] for r in rows if r["item"] == item)
        d = np.mean([float(r["depth_m"]) for r in rows if r["item"] == item])
        msg = f"[{session}] {method} {item}: 距离 {d:.3f} m，{len(v)} 次，均值 {v.mean():.2f} mm，σ {v.std(ddof=1) if len(v) > 1 else 0:.2f} mm"
        if t:
            msg += f"，真值 {float(t):.2f} mm，误差 {v.mean() - float(t):+.2f} mm ({(v.mean() - float(t)) / float(t) * 100:+.2f}%)"
        log(msg)
    if not rows:
        log("没有测到有效数据（棋盘没检测到或该处视差无效）")
    return rows


# =============================== 汇总报告 ===============================
def make_report(log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    if not RECORDS.exists():
        raise RuntimeError("还没有测量记录")
    with open(RECORDS, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault((r["session"], r["method"], r["item"]), []).append(r)

    summary = []
    for (s, m, it), rs in groups.items():
        v = np.array([float(r["measured_mm"]) for r in rs])
        t = float(rs[0]["true_mm"]) if rs[0]["true_mm"] else np.nan
        summary.append(dict(session=s, method=m, item=it, n=len(v),
                            depth_m=np.mean([float(r["depth_m"]) for r in rs]),
                            true_mm=t, mean_mm=v.mean(), error_mm=v.mean() - t,
                            rel_error_pct=(v.mean() - t) / t * 100 if t == t else np.nan,
                            std_mm=v.std(ddof=1) if len(v) > 1 else 0.0, range_mm=v.max() - v.min()))
    summary.sort(key=lambda r: (r["method"], r["item"], r["depth_m"]))

    keys = ["session", "method", "item", "n", "depth_m", "true_mm", "mean_mm", "error_mm", "rel_error_pct", "std_mm", "range_mm"]
    with open(C.MEASURE_DIR / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in summary:
            w.writerow({k: (f"{r[k]:.2f}" if isinstance(r[k], float) else r[k]) for k in keys})
    md = ["| 方法 | 测量项 | 距离(m) | 次数 | 真值(mm) | 均值(mm) | 绝对误差(mm) | 相对误差(%) | 标准差σ(mm) | 极差(mm) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        md.append(f"| {r['method']} | {r['item']} | {r['depth_m']:.3f} | {r['n']} | {r['true_mm']:.1f} | {r['mean_mm']:.2f} | "
                  f"{r['error_mm']:+.2f} | {r['rel_error_pct']:+.2f} | {r['std_mm']:.2f} | {r['range_mm']:.2f} |")
    (C.MEASURE_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")

    # 图 1：绝对误差 vs 距离（误差棒 = 重复测量标准差）
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (m, it) in sorted({(r["method"], r["item"]) for r in summary}):
        rs = [r for r in summary if r["method"] == m and r["item"] == it and r["true_mm"] == r["true_mm"]]
        if rs:
            ax.errorbar([r["depth_m"] for r in rs], [r["error_mm"] for r in rs], yerr=[r["std_mm"] for r in rs],
                        marker="o", capsize=4, label=f"{m} - {it}")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("测量距离 (m)"); ax.set_ylabel("绝对误差 = 测量均值 - 真值 (mm)")
    ax.set_title("绝对精度：误差随距离变化（误差棒为重复测量 σ）"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(C.MEASURE_DIR / "error_vs_distance.png", dpi=150); plt.close(fig)

    # 图 2：重复精度——每组多次测量值的分布
    labels, data = [], []
    for r in summary:
        rs = groups[(r["session"], r["method"], r["item"])]
        labels.append(f"{r['method']}\n{r['item']}\n{r['depth_m']:.2f}m")
        data.append([float(x["measured_mm"]) - (r["true_mm"] if r["true_mm"] == r["true_mm"] else r["mean_mm"]) for x in rs])
    fig, ax = plt.subplots(figsize=(max(7, len(data) * 0.9), 4.5))
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("单次测量误差 (mm)"); ax.set_title("重复精度：同一位置多次测量的分布")
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(C.MEASURE_DIR / "repeatability.png", dpi=150); plt.close(fig)

    # 图 3：最近一组的逐次测量曲线
    last = summary and max(groups, key=lambda k: k[0])
    if last:
        rs = groups[last]
        v = [float(x["measured_mm"]) for x in rs]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(range(1, len(v) + 1), v, "o-", label="测量值")
        if rs[0]["true_mm"]:
            ax.axhline(float(rs[0]["true_mm"]), color="r", ls="--", label="真值")
        ax.set_xlabel("测量次数"); ax.set_ylabel("长度 (mm)"); ax.set_title(f"逐次测量：{last[1]} {last[2]}")
        ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
        fig.savefig(C.MEASURE_DIR / "repeat_curve.png", dpi=150); plt.close(fig)

    log("\n".join(md))
    log(f"已生成 summary.csv / summary.md / error_vs_distance.png / repeatability.png / repeat_curve.png 于 {C.MEASURE_DIR}")
    return summary


# =============================== 实时测量 ===============================
def live(mode, method, n, true_mm, cam):
    rect = Rectifier(load_calib())
    matcher = make_matcher(method)
    cap = open_camera(cam)
    pts, win = [], "measure (left rectified)"

    def on_mouse(ev, x, y, *_):
        if mode == "points" and ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x * 2, y * 2))  # 显示缩小了一半
            del pts[:-2]

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    print("空格：连续测 n 帧；c：清除点；q：退出")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        L, R = rect(*split_frame(frame))
        show = L.copy()
        for p in pts:
            cv2.circle(show, (int(p[0]), int(p[1])), 6, (0, 0, 255), -1)
        if len(pts) == 2:
            cv2.line(show, tuple(map(int, pts[0])), tuple(map(int, pts[1])), (0, 0, 255), 2)
        cv2.imshow(win, cv2.resize(show, None, fx=0.5, fy=0.5))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            pts.clear()
        if k == ord(" "):
            if mode == "points" and len(pts) < 2:
                print("先在图上点两个端点"); continue
            frames = []
            for i in range(n):
                ok, frame = cap.read()
                if not ok:
                    break
                L, R = rect(*split_frame(frame))
                frames.append((L, matcher(L, R)))
                print(f"\r采集 {i + 1}/{n}", end="")
            print()
            run_session(frames, method, mode, rect.Q, pts if mode == "points" else None, true_mm)
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["board", "points", "report"])
    ap.add_argument("--method", default="raft")
    ap.add_argument("--n", type=int, default=20, help="每个位置连续测量次数")
    ap.add_argument("--true", type=float, help="points 模式下物体真实长度（mm）")
    ap.add_argument("--cam", type=int, default=C.CAM_INDEX)
    a = ap.parse_args()
    if a.mode == "report":
        make_report()
    else:
        live(a.mode, a.method, a.n, a.true, a.cam)


if __name__ == "__main__":
    main()
