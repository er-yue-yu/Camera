"""Web 操作界面：在浏览器里完成采集、标定、重建、实时点云和测量。

用法：python web_ui.py [--cam 1] [--port 5000] [--host 0.0.0.0]
浏览器打开 http://127.0.0.1:5000
"""
import argparse
import threading
import time
import traceback
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

import config as C
import stereo_core as S
import step8_measure as M

app = Flask(__name__, static_folder=str(C.ROOT / "web"), static_url_path="/static")


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None            # 最新原始帧
        self.cam_error = ""
        self.rect = None             # Rectifier
        self.calib_info = {}
        self.live_method = "realtime"
        self.live_scale = 1.0
        self.live_on = False         # 是否在计算实时视差
        self.live = None             # (L_rect, disp, 时间)
        self.live_fps = 0.0
        self.points = []             # 测量点（校正后左图像素）
        self.live_length = None
        self.matchers = {}
        self.busy = ""
        self.logs = []

    def log(self, msg):
        line = f"{datetime.now():%H:%M:%S} {msg}"
        print(line)
        self.logs = (self.logs + [line])[-200:]


st = State()
try:
    import torch
    DEVICE = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU（未检测到 CUDA）"
except ImportError:
    DEVICE = "未安装 PyTorch（只能用 SGBM）"


def load_rect():
    try:
        c = S.load_calib()
        st.rect = S.Rectifier(c)
        st.calib_info = dict(rms=round(float(c.get("rms_reprojection_error", -1)), 3),
                             baseline_mm=round(st.rect.baseline * 1000, 2), f_px=round(st.rect.f, 1))
    except Exception as e:
        st.rect, st.calib_info = None, {"error": str(e)}


def get_matcher(name, scale=1.0):
    key = (name, scale)
    if key not in st.matchers:
        st.log(f"加载匹配算法 {name} …")
        st.matchers[key] = S.make_matcher(name) if name == "sgbm" else S.make_matcher(name, scale=scale)
    return st.matchers[key]


def camera_loop(cam):
    while True:
        try:
            cap = S.open_camera(cam)
            st.cam_error = ""
            while True:
                ok, f = cap.read()
                if not ok:
                    raise RuntimeError("读取画面失败")
                st.frame = f
        except Exception as e:
            st.cam_error = str(e)
            time.sleep(2)


def live_loop():
    """实时视差：只在打开实时视差 / 实时点云时计算。"""
    t_last = time.time()
    while True:
        if not st.live_on or st.frame is None or st.rect is None or st.busy:
            time.sleep(0.05)
            continue
        try:
            L, R = st.rect(*S.split_frame(st.frame))
            m = st.live_method
            disp = get_matcher(m, 1.0 if m == "sgbm" else st.live_scale)(L, R)
            st.live = (L, disp, time.time())
            if len(st.points) == 2:
                r = M.measure_points(disp, st.rect.Q, *st.points)
                st.live_length = None if r is None else round(r[1], 1)
            now = time.time()
            st.live_fps = 0.8 * st.live_fps + 0.2 / max(now - t_last, 1e-3)
            t_last = now
        except Exception as e:
            st.log(f"实时视差出错：{e}")
            st.live_on = False


def jpeg(img, q=80):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def render(view):
    if st.frame is None:
        img = np.zeros((360, 640, 3), np.uint8)
        cv2.putText(img, "no camera: " + st.cam_error[:40], (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return img
    L, R = S.split_frame(st.frame)
    if view == "raw" or st.rect is None:
        return cv2.resize(np.hstack([L, R]), None, fx=0.5, fy=0.5)
    if view == "rect":
        Lr, Rr = st.rect(L, R)
        return cv2.resize(S.draw_epilines(Lr, Rr, 40), None, fx=0.5, fy=0.5)
    if view == "left":
        img = st.rect(L, R)[0]
    else:  # disp / depth
        if st.live is None:
            return np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8)
        if view == "depth":
            img = S.colorize_depth(S.disp_to_depth(st.live[1], st.rect))
        else:
            img = S.colorize_disp(st.live[1])
        cv2.putText(img, f"{st.live_method}  {st.live_fps:.1f} fps", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    for p in st.points:
        cv2.circle(img, (int(p[0]), int(p[1])), 7, (255, 255, 255), -1)
        cv2.circle(img, (int(p[0]), int(p[1])), 5, (0, 0, 255), -1)
    if len(st.points) == 2:
        cv2.line(img, tuple(map(int, st.points[0])), tuple(map(int, st.points[1])), (0, 0, 255), 2)
        if st.live_length:
            cv2.putText(img, f"{st.live_length:.1f} mm", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
    return img


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/stream")
def stream():
    view = request.args.get("view", "raw")

    def gen():
        while True:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg(render(view)) + b"\r\n"
            time.sleep(0.05)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/files/<path:p>")
def files(p):
    return send_from_directory(C.ROOT, p)


@app.route("/api/status")
def status():
    return jsonify(cam_error=st.cam_error, calib=st.calib_info, live_method=st.live_method, live_on=st.live_on,
                   fps=round(st.live_fps, 1), points=st.points, length=st.live_length, busy=st.busy,
                   calib_pairs=len(S.list_pairs(C.CALIB_IMG_DIR)),
                   mono_left=len(list(C.MONO_LEFT_DIR.glob("left_*.*"))) if C.MONO_LEFT_DIR.exists() else 0,
                   mono_right=len(list(C.MONO_RIGHT_DIR.glob("right_*.*"))) if C.MONO_RIGHT_DIR.exists() else 0,
                   scene_pairs=len(S.list_pairs(C.SCENE_DIR)),
                   device=DEVICE, logs=st.logs[-60:])


def task(name, fn):
    """耗时操作统一入口：同一时间只做一件事，出错写进日志。"""
    if st.busy:
        return jsonify(ok=False, msg=f"正在{st.busy}，请稍等")
    st.busy = name
    try:
        return jsonify(ok=True, **(fn() or {}))
    except Exception as e:
        traceback.print_exc()
        st.log(f"{name}失败：{e}")
        return jsonify(ok=False, msg=str(e))
    finally:
        st.busy = ""


@app.post("/api/capture")
def capture():
    kind = request.json.get("kind", "scene")   # mono / calib / scene

    def run():
        if st.frame is None:
            raise RuntimeError("没有相机画面")
        L, R = S.split_frame(st.frame)
        p = (C.BOARD_COLS, C.BOARD_ROWS)
        okl = okr = True
        if kind in ("calib", "mono"):
            okl = cv2.findChessboardCorners(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), p, cv2.CALIB_CB_FAST_CHECK)[0]
            okr = cv2.findChessboardCorners(cv2.cvtColor(R, cv2.COLOR_BGR2GRAY), p, cv2.CALIB_CB_FAST_CHECK)[0]
        if kind == "mono":
            if not (okl or okr):
                raise RuntimeError("左右都没有检测到完整棋盘")
            saved = []
            for ok, side, img, d in ((okl, "left", L, C.MONO_LEFT_DIR), (okr, "right", R, C.MONO_RIGHT_DIR)):
                if ok:
                    d.mkdir(parents=True, exist_ok=True)
                    i = S.next_index(d, side)
                    cv2.imwrite(str(d / f"{side}_{i:03d}.png"), img)
                    saved.append(f"{'左' if side == 'left' else '右'} {i:03d}")
            st.log("已保存单目图：" + "、".join(saved))
            return dict(saved=saved)
        if kind == "calib" and not (okl and okr):
            raise RuntimeError("左右图没有都检测到完整棋盘，换个角度再拍")
        folder = C.CALIB_IMG_DIR if kind == "calib" else C.SCENE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        i = S.next_index(folder)
        cv2.imwrite(str(folder / f"left_{i:03d}.png"), L)
        cv2.imwrite(str(folder / f"right_{i:03d}.png"), R)
        st.log(f"已保存{'标定' if kind == 'calib' else '场景'}图对 {i:03d}")
        return dict(index=i)
    return task("采集", run)


@app.post("/api/import_calib")
def import_calib():
    """导入以前拍的标定图（可多选；left_/right_ 图对、左右并排整帧、单独的单目图），逐张检查合格才收下。"""
    import tempfile
    from pathlib import Path
    from step3_calibrate import import_images
    files = request.files.getlist("files")

    def run():
        with tempfile.TemporaryDirectory() as tmp:
            for f in files:
                f.save(str(Path(tmp) / Path(f.filename).name))
            ok, total, mono = import_images([tmp], log=st.log)
        return dict(accepted=ok, total=total, mono=mono)
    return task("导入标定图", run)


@app.post("/api/calibrate")
def calibrate():
    def run():
        from step3_calibrate import calibrate as cal
        _, lines = cal(C.CALIB_IMG_DIR, float(request.json.get("drop", 1.0)), log=st.log)
        load_rect()
        st.matchers.clear()
        return dict(lines=lines, check="/files/calib/rectify_check.png?t=" + str(time.time()))
    return task("标定", run)


@app.post("/api/live")
def live():
    d = request.json
    st.live_method = d.get("method", st.live_method)
    st.live_scale = float(d.get("scale", st.live_scale))
    st.live_on = bool(d.get("on", True))
    st.live = None
    return jsonify(ok=True)


@app.post("/api/points")
def points():
    pts = request.json.get("points", [])
    st.points = [tuple(map(float, p)) for p in pts][-2:]
    st.live_length = None
    return jsonify(ok=True, points=st.points)


@app.post("/api/reconstruct")
def reconstruct():
    d = request.json

    def run():
        if st.frame is None or st.rect is None:
            raise RuntimeError("需要相机画面和标定文件")
        Lraw, Rraw = S.split_frame(st.frame)
        n = S.next_index(C.SCENE_DIR)
        C.SCENE_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(C.SCENE_DIR / f"left_{n:03d}.png"), Lraw)
        cv2.imwrite(str(C.SCENE_DIR / f"right_{n:03d}.png"), Rraw)
        L, R = st.rect(Lraw, Rraw)
        for p in (C.RECT_DIR, C.DISP_DIR, C.CLOUD_DIR):
            p.mkdir(parents=True, exist_ok=True)
        tag = f"{n:03d}"
        cv2.imwrite(str(C.RECT_DIR / f"left_{tag}.png"), L)
        cv2.imwrite(str(C.RECT_DIR / f"right_{tag}.png"), R)
        cv2.imwrite(str(C.RECT_DIR / f"epilines_{tag}.png"), S.draw_epilines(L, R))
        out = dict(id=tag, rect=f"/files/output/rectified/epilines_{tag}.png", results=[])
        methods = ["sgbm", "raft"] if d.get("method", "both") == "both" else [d["method"]]
        disps = {}
        for m in methods:
            matcher = get_matcher(m, float(d.get("scale", 1.0)))
            disp, dt = S.timed(matcher, L, R)
            disps[m] = disp
            np.save(C.DISP_DIR / f"{tag}_{m}.npy", disp)
            cv2.imwrite(str(C.DISP_DIR / f"{tag}_{m}_color.png"), S.colorize_disp(disp))
            pts, rgb = S.disp_to_points(disp, st.rect.Q, L)
            S.save_ply(C.CLOUD_DIR / f"{tag}_{m}.ply", pts, rgb)
            S.save_pcd(C.CLOUD_DIR / f"{tag}_{m}.pcd", pts, rgb)
            valid = 100.0 * np.count_nonzero(disp) / disp.size
            st.log(f"{tag} {matcher.name}: {dt * 1000:.0f} ms，有效像素 {valid:.1f}%，{len(pts)} 点")
            out["results"].append(dict(method=m, name=matcher.name, ms=round(dt * 1000), valid=round(valid, 1),
                                       points=len(pts), disp=f"/files/output/disparity/{tag}_{m}_color.png",
                                       ply=f"/files/output/pointcloud/{tag}_{m}.ply",
                                       pcd=f"/files/output/pointcloud/{tag}_{m}.pcd"))
        if d.get("mesh"):
            from step7_mesh import build_mesh
            m = "raft" if "raft" in disps else methods[0]
            build_mesh(C.CLOUD_DIR / f"{tag}_{m}.ply", log=st.log)
            out["mesh"] = {k: f"/files/output/mesh/{tag}_{m}_mesh.{k}" for k in ("ply", "obj", "stl")}
        return out
    return task("重建", run)


@app.route("/api/cloud")
def cloud():
    """实时点云：返回降采样后的点（float32 xyz + uint8 rgb），给前端 three.js 显示。
    since=上一帧时间戳：没有新视差时返回 204，不重复传；点数上限 max（默认 60000），超出随机抽取。"""
    st.live_on = True
    if st.live is None or st.rect is None:
        return Response(status=204)
    L, disp, ts = st.live
    if request.args.get("since") == f"{ts:.6f}":
        return Response(status=204)
    step = int(request.args.get("step", 4))
    cap = int(request.args.get("max", 60000))
    pts, rgb = S.disp_to_points(disp, st.rect.Q, L, step=step)
    if len(pts) > cap:
        sel = np.random.default_rng(0).choice(len(pts), cap, replace=False)
        pts, rgb = pts[sel], rgb[sel]
    n = np.array([len(pts)], np.uint32)
    r = Response(n.tobytes() + pts.astype(np.float32).tobytes() + rgb.astype(np.uint8).tobytes(),
                 mimetype="application/octet-stream")
    r.headers["X-Ts"] = f"{ts:.6f}"
    return r


@app.post("/api/measure")
def measure():
    d = request.json

    def run():
        mode, n = d.get("mode", "board"), int(d.get("n", 20))
        method = d.get("method", "raft")
        true_mm = float(d["true_mm"]) if d.get("true_mm") else None
        if mode == "points" and len(st.points) != 2:
            raise RuntimeError("先在“校正左图”上点两个端点")
        matcher = get_matcher(method)
        frames = []
        for i in range(n):
            f = st.frame
            L, R = st.rect(*S.split_frame(f))
            frames.append((L, matcher(L, R)))
            while st.frame is f:  # 等下一帧
                time.sleep(0.005)
        st.log(f"连续采集 {len(frames)} 帧，开始计算")
        rows = M.run_session(frames, method, mode, st.rect.Q, st.points if mode == "points" else None,
                             true_mm, log=st.log)
        return dict(rows=len(rows))
    return task("测量", run)


@app.post("/api/report")
def report():
    def run():
        summary = M.make_report(log=st.log)
        keys = ["method", "item", "depth_m", "n", "true_mm", "mean_mm", "error_mm", "rel_error_pct", "std_mm", "range_mm"]
        rows = [{k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in keys} for r in summary]
        t = time.time()
        return dict(rows=rows, images=[f"/files/output/measure/{n}?t={t}" for n in
                                       ("error_vs_distance.png", "repeatability.png", "repeat_curve.png")],
                    csv="/files/output/measure/records.csv")
    return task("生成报告", run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=C.CAM_INDEX)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    load_rect()
    threading.Thread(target=camera_loop, args=(a.cam,), daemon=True).start()
    threading.Thread(target=live_loop, daemon=True).start()
    print(f"打开浏览器：http://127.0.0.1:{a.port}")
    app.run(host=a.host, port=a.port, threaded=True)


if __name__ == "__main__":
    main()
