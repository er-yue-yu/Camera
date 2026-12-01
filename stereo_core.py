"""双目三维重建公共模块：相机、标定读写、极线校正、立体匹配（SGBM / RAFT-Stereo）、点云与测量。"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # 让 msmf 打开相机快很多
import cv2
import numpy as np

import config as C

# ---------------------------------------------------------------------------
# Windows 下 cv2.imread / cv2.imwrite / cv2.FileStorage 不支持中文路径：
# 写入会“静默失败”（返回 False 但不报错），读取返回 None。
# 这里统一换成先编码再用 numpy 读写文件的版本；所有脚本都 import 本模块，因此全局生效。
# ---------------------------------------------------------------------------
_cv_imread, _cv_imwrite = cv2.imread, cv2.imwrite


def imread(path, flags=cv2.IMREAD_COLOR):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (FileNotFoundError, OSError):
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path, img, params=None):
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img, params or [])
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True


cv2.imread, cv2.imwrite = imread, imwrite


def o3d_write(fn, path, obj):
    """open3d 写文件（中文路径失败时先写到临时英文目录再移动过去）。fn 如 o3d.io.write_point_cloud。"""
    import shutil
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if fn(str(path), obj) and path.exists():
            return True
    except Exception:
        pass
    tmp = Path(tempfile.mkdtemp(dir=_ascii_tmp())) / ("x" + path.suffix)
    ok = fn(str(tmp), obj)
    if ok:
        shutil.move(str(tmp), str(path))
    return ok


def o3d_read(fn, path):
    """open3d 读文件（中文路径时先复制到临时英文目录）。fn 如 o3d.io.read_point_cloud。"""
    import shutil
    import tempfile
    path = Path(path)
    if str(path).isascii():
        return fn(str(path))
    tmp = Path(tempfile.mkdtemp(dir=_ascii_tmp())) / ("x" + path.suffix)
    shutil.copy(str(path), str(tmp))
    return fn(str(tmp))


def _ascii_tmp():
    import tempfile
    t = tempfile.gettempdir()
    if t.isascii():
        return t
    d = Path(os.environ.get("SystemDrive", "C:") + "\\stereo_tmp") if sys.platform.startswith("win") else Path("/tmp/stereo_tmp")
    d.mkdir(exist_ok=True)
    return str(d)


# =============================== 相机 ===============================
def _fourcc(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00") or "?"


def _open(index, api):
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        return None
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, mjpg)          # 有的驱动要求先设格式再设分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_H)
    cap.set(cv2.CAP_PROP_FOURCC, mjpg)          # 有的驱动设分辨率后会重置格式，再设一次
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _measure(cap, n=12):
    for _ in range(3):
        cap.read()
    t, ok_n = time.time(), 0
    for _ in range(n):
        ok_n += cap.read()[0]
    return ok_n / max(time.time() - t, 1e-3)


def open_camera(index=C.CAM_INDEX, verbose=True):
    """打开左右并排输出的双目相机。
    2560×720 必须走 MJPG 压缩：未压缩的 YUY2 每帧 3.7 MB，USB 只够 3~5 帧/秒。
    Windows 的 DirectShow（dshow）常常不听 MJPG 设置、退回 YUY2；Media Foundation（msmf，
    OpenCV 默认、老师代码用的就是它）一般会自动选 MJPG。CAM_BACKEND=auto 时两个都试，留实测最快的。"""
    if not sys.platform.startswith("win"):
        cands = [("any", cv2.CAP_ANY)]
    else:
        mode = getattr(C, "CAM_BACKEND", "auto")
        allb = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}
        cands = list(allb.items()) if mode == "auto" else [(mode, allb.get(mode, cv2.CAP_ANY))]
    best = None
    for name, api in cands:
        cap = _open(index, api)
        if cap is None:
            if verbose:
                print(f"相机 {index}：{name} 打不开")
            continue
        fps = _measure(cap) if len(cands) > 1 else cap.get(cv2.CAP_PROP_FPS)
        if verbose:
            print(f"相机 {index} [{name}]：{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
                  f"格式 {_fourcc(cap)!r} {'实测' if len(cands) > 1 else '标称'} {fps:.0f} fps")
        if best is None or fps > best[0]:
            if best:
                best[1].release()
            best = (fps, cap, name)
        else:
            cap.release()
        if len(cands) > 1 and fps >= 20:      # 够快就不再试下一个
            break
    if best is None:
        raise RuntimeError(f"无法打开摄像头 {index}，试试 --cam 0 / 2")
    fps, cap, name = best
    if verbose:
        print(f"使用 {name}")
        if len(cands) > 1 and fps < 10:
            print("⚠️ 两种后端都只有个位数帧率：换 USB 3.0 口（蓝色）或不经过扩展坞直插再试")
    return cap


class Fps:
    """滑动平均帧率。"""
    def __init__(self):
        self.t, self.v = time.time(), 0.0

    def tick(self):
        now = time.time()
        dt, self.t = now - self.t, now
        self.v = 0.9 * self.v + 0.1 * (1.0 / dt) if dt > 0 else self.v
        return self.v


class BoardDetector:
    """后台线程检测棋盘：在半分辨率灰度图上找角点，主循环显示不会被卡住。
    （杂乱背景下 findChessboardCorners 可能要几百毫秒到 1 秒多，放在主循环里画面就会一卡一卡。）"""
    def __init__(self, scale=0.5):
        import threading
        self.scale, self.lock = scale, threading.Lock()
        self.frame, self.res, self.res_t, self.alive = None, (None, None), 0.0, True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def push(self, left, right):
        with self.lock:
            self.frame = (left, right)

    def _find(self, img):
        g = cv2.cvtColor(cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCorners(g, (C.BOARD_COLS, C.BOARD_ROWS),
                                          cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH)
        return c / self.scale if ok else None

    def _run(self):
        while self.alive:
            with self.lock:
                f, self.frame = self.frame, None
            if f is None:
                time.sleep(0.005); continue
            r = (self._find(f[0]), self._find(f[1]))
            with self.lock:
                self.res, self.res_t = r, time.time()

    def result(self, max_age=0.6):
        """最近一次检测结果 (左角点, 右角点)；太旧就当没检测到。"""
        with self.lock:
            return self.res if time.time() - self.res_t < max_age else (None, None)

    def stop(self):
        self.alive = False


def split_frame(frame):
    """把一帧切成左、右两张图。"""
    if frame.shape[1] != C.FRAME_W or frame.shape[0] != C.FRAME_H:
        frame = cv2.resize(frame, (C.FRAME_W, C.FRAME_H))
    w = frame.shape[1] // 2
    return frame[:, :w].copy(), frame[:, w:].copy()


def list_pairs(folder):
    """返回 folder 中按编号配对的 (left, right) 路径列表。"""
    folder = Path(folder)
    pairs = []
    for lf in sorted(folder.glob("left_*.*")):
        rf = lf.with_name(lf.name.replace("left_", "right_", 1))
        if rf.exists():
            pairs.append((lf, rf))
    return pairs


def next_index(folder, prefix="left"):
    nums = [int(p.stem.split("_")[-1]) for p in Path(folder).glob(f"{prefix}_*.*") if p.stem.split("_")[-1].isdigit()]
    return max(nums) + 1 if nums else 0


# =============================== 标定读写 ===============================
CALIB_KEYS = ["left_camera_matrix", "left_distortion_coefficients",
              "right_camera_matrix", "right_distortion_coefficients",
              "rotation_matrix", "translation_vector", "essential_matrix", "fundamental_matrix",
              "R1", "R2", "P1", "P2", "Q"]


def save_calib(path, calib):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fs = cv2.FileStorage(".xml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY)  # 先写到内存，支持中文路径
    for k in ["rms_reprojection_error", "image_width", "image_height"]:
        if k in calib:
            fs.write(k, float(calib[k]) if "rms" in k else int(calib[k]))
    for k in CALIB_KEYS + ["validPixROI1", "validPixROI2"]:
        if k in calib:
            fs.write(k, np.asarray(calib[k], dtype=np.float64))
    path.write_text(fs.releaseAndGetString(), encoding="utf-8")


def load_calib(path=C.CALIB_FILE):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到标定文件 {path}，请先运行 step3_calibrate.py")
    fs = cv2.FileStorage(path.read_text(encoding="utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    c = {}
    for k in CALIB_KEYS:
        c[k] = fs.getNode(k).mat()
    for k in ["rms_reprojection_error", "image_width", "image_height"]:
        n = fs.getNode(k)
        if not n.empty():
            c[k] = n.real()
    fs.release()
    c["image_size"] = (int(c.get("image_width", C.IMG_W)), int(c.get("image_height", C.IMG_H)))
    return c


class Rectifier:
    """用标定结果做畸变校正 + 极线校正（左右图对应点落在同一行）。"""

    def __init__(self, calib):
        self.c = calib
        size = calib["image_size"]
        self.m1 = cv2.initUndistortRectifyMap(calib["left_camera_matrix"], calib["left_distortion_coefficients"],
                                              calib["R1"], calib["P1"], size, cv2.CV_16SC2)
        self.m2 = cv2.initUndistortRectifyMap(calib["right_camera_matrix"], calib["right_distortion_coefficients"],
                                              calib["R2"], calib["P2"], size, cv2.CV_16SC2)
        Q = calib["Q"]
        self.Q = Q
        self.f = float(Q[2, 3])                     # 校正后焦距（像素）
        self.baseline = float(1.0 / abs(Q[3, 2]))   # 基线（米）
        self.cx, self.cy = float(-Q[0, 3]), float(-Q[1, 3])
        self.doffs = float(Q[3, 3] / Q[3, 2]) if Q[3, 2] else 0.0  # 左右主点差（CALIB_ZERO_DISPARITY 时为 0）

    def __call__(self, left, right):
        return (cv2.remap(left, *self.m1, cv2.INTER_LINEAR),
                cv2.remap(right, *self.m2, cv2.INTER_LINEAR))


def draw_epilines(left, right, step=40):
    both = np.hstack([left, right])
    for y in range(step // 2, both.shape[0], step):
        cv2.line(both, (0, y), (both.shape[1] - 1, y), (0, 255, 0), 1, cv2.LINE_AA)
    return both


# =============================== 立体匹配：SGBM ===============================
class SGBMMatcher:
    """传统方法：半全局块匹配 SGBM + 左右一致性 + WLS 滤波（有 opencv-contrib 时）。"""
    name = "SGBM"

    def __init__(self, num_disp=256, block=5, wls=True):
        ch = 3
        self.left = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=num_disp, blockSize=block,
            P1=8 * ch * block ** 2, P2=32 * ch * block ** 2,
            disp12MaxDiff=1, preFilterCap=63, uniquenessRatio=10,
            speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.wls = None
        if wls and hasattr(cv2, "ximgproc"):
            self.right = cv2.ximgproc.createRightMatcher(self.left)
            self.wls = cv2.ximgproc.createDisparityWLSFilter(self.left)
            self.wls.setLambda(8000.0)
            self.wls.setSigmaColor(1.2)

    def __call__(self, left, right):
        gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        dl = self.left.compute(gl, gr)
        if self.wls is not None:
            dr = self.right.compute(gr, gl)
            d = self.wls.filter(dl, left, disparity_map_right=dr)
            conf = self.wls.getConfidenceMap()
            disp = d.astype(np.float32) / 16.0
            disp[(conf < 50) | (dl <= 0)] = 0  # 低置信度、原始无效的点去掉，保证测量可靠
        else:
            disp = dl.astype(np.float32) / 16.0
        disp[disp <= 0] = 0
        return disp


# =============================== 立体匹配：RAFT-Stereo ===============================
RAFT_MODELS = {
    # 名字: (权重文件, 结构参数, 默认迭代次数)
    "middlebury": ("raftstereo-middlebury.pth", {}, 32),          # 精度最好，官方推荐用于真实场景
    "eth3d": ("raftstereo-eth3d.pth", {}, 32),
    "realtime": ("raftstereo-realtime.pth",                       # 轻量实时版
                 dict(shared_backbone=True, n_downsample=3, n_gru_layers=2, slow_fast_gru=True), 7),
}


class RAFTMatcher:
    """深度学习方法：RAFT-Stereo（3DV 2021 最佳学生论文，KITTI 2015 榜单开源方法），只做推理。

    scale < 1 时先缩小再推理、再把视差放大回原分辨率，显存小或要更快时用（4060 8GB 用 1.0 即可）。
    """

    def __init__(self, model="middlebury", iters=None, scale=1.0, device=None, fp16=True):
        import argparse
        import torch
        sys.path.insert(0, str(C.ROOT / "raft_stereo"))
        from core.raft_stereo import RAFTStereo

        fname, arch, default_iters = RAFT_MODELS[model]
        wpath = C.WEIGHTS_DIR / fname
        if not wpath.exists():
            raise FileNotFoundError(f"缺少权重 {wpath}，先运行：python download_weights.py")
        a = argparse.Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=False,
                               corr_levels=4, corr_radius=4, n_downsample=2, context_norm="batch",
                               slow_fast_gru=False, n_gru_layers=3, mixed_precision=False)
        for k, v in arch.items():
            setattr(a, k, v)
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        a.mixed_precision = fp16 and self.device == "cuda"
        net = RAFTStereo(a)
        sd = torch.load(str(wpath), map_location="cpu")
        net.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
        self.net = net.to(self.device).eval()
        self.iters = iters or default_iters
        self.scale = scale
        self.name = f"RAFT-Stereo({model})"
        if self.device == "cpu":
            print("⚠️ 未检测到 CUDA，RAFT 在 CPU 上会很慢；建议安装 CUDA 版 PyTorch")

    def __call__(self, left, right):
        torch = self.torch
        h, w = left.shape[:2]
        if self.scale != 1.0:
            left = cv2.resize(left, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

        def to_t(img):
            t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None]
            return t.to(self.device)

        l, r = to_t(left), to_t(right)
        H, W = l.shape[-2:]
        ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
        pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
        l = torch.nn.functional.pad(l, pad, mode="replicate")
        r = torch.nn.functional.pad(r, pad, mode="replicate")
        with torch.no_grad():
            _, flow = self.net(l, r, iters=self.iters, test_mode=True)
        flow = flow[..., pad[2]:pad[2] + H, pad[0]:pad[0] + W]
        disp = (-flow[0, 0]).float().cpu().numpy()
        if self.scale != 1.0:
            disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR) / self.scale
        disp[disp <= 0] = 0
        return disp


def make_matcher(method="raft", **kw):
    method = method.lower()
    if method == "sgbm":
        return SGBMMatcher()
    if method in ("raft", "middlebury"):
        return RAFTMatcher("middlebury", **kw)
    if method in RAFT_MODELS:
        return RAFTMatcher(method, **kw)
    raise ValueError(f"未知方法 {method}，可选 sgbm / raft / realtime / eth3d")


def timed(matcher, left, right):
    t = time.time()
    disp = matcher(left, right)
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass
    return disp, time.time() - t


# =============================== 可视化与点云 ===============================
def colorize_disp(disp, vmax=None):
    valid = disp > 0
    vmax = vmax or (np.percentile(disp[valid], 99) if valid.any() else 1.0)
    v = np.clip(disp / max(vmax, 1e-6) * 255, 0, 255).astype(np.uint8)
    col = cv2.applyColorMap(v, cv2.COLORMAP_TURBO)
    col[~valid] = 0
    return col


def disp_to_depth(disp, rect):
    """视差 → 深度图 Z（米）：Z = f·B / (d + doffs)，无效处为 0。"""
    z = np.zeros_like(disp, dtype=np.float32)
    m = disp > 0
    z[m] = rect.f * rect.baseline / (disp[m] + rect.doffs)
    return z


def colorize_depth(depth, zmin=C.Z_MIN, zmax=1.5, bar=True):
    """深度着色：近处红、远处蓝，右侧带米制刻度条。"""
    valid = (depth > zmin) & (depth < C.Z_MAX)
    t = np.clip((depth - zmin) / (zmax - zmin), 0, 1)
    col = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO)
    col[~valid] = 0
    if bar:
        h = col.shape[0]
        b = np.zeros((h, 90, 3), np.uint8)
        ramp = np.linspace(255, 0, h - 40).astype(np.uint8)[:, None].repeat(24, 1)
        b[20:h - 20, 10:34] = cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO)
        for v in np.linspace(zmin, zmax, 6):
            y = int(20 + (v - zmin) / (zmax - zmin) * (h - 41))
            cv2.putText(b, f"{v:.2f}m", (38, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        col = np.hstack([col, b])
    return col


def disp_to_points(disp, Q, color_bgr, z_range=(C.Z_MIN, C.Z_MAX), step=1):
    """视差 → 三维点（米，左相机坐标系）+ RGB 颜色。"""
    xyz = cv2.reprojectImageTo3D(disp.astype(np.float32), Q)
    if step > 1:  # 实时显示时隔点取样，减少点数
        xyz, disp, color_bgr = xyz[::step, ::step], disp[::step, ::step], color_bgr[::step, ::step]
    z = xyz[..., 2]
    m = (disp > 0) & np.isfinite(z) & (z > z_range[0]) & (z < z_range[1])
    pts = xyz[m].astype(np.float32)
    rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)[m]
    return pts, rgb


def save_ply(path, pts, rgb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data["x"], data["y"], data["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    data["red"], data["green"], data["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        f.write(data.tobytes())


def save_pcd(path, pts, rgb):
    """PCL 的 PCD 格式（二进制，带 rgb），CloudCompare / PCL / Open3D 都能直接打开。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb_u32 = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2].astype(np.uint32)
    data = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    data["x"], data["y"], data["z"], data["rgb"] = pts[:, 0], pts[:, 1], pts[:, 2], rgb_u32
    header = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z rgb\n"
              "SIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
              f"WIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA binary\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())


# =============================== 测量 ===============================
def sample_disp(disp, x, y, r=2):
    """在 (x, y) 周围 (2r+1)² 窗口取有效视差中值，减小单点噪声。"""
    h, w = disp.shape
    x0, x1 = max(0, int(round(x)) - r), min(w, int(round(x)) + r + 1)
    y0, y1 = max(0, int(round(y)) - r), min(h, int(round(y)) + r + 1)
    win = disp[y0:y1, x0:x1]
    v = win[win > 0]
    return float(np.median(v)) if v.size else 0.0


def pixel_to_3d(x, y, d, Q):
    """单个像素 + 视差 → 三维点（米）。"""
    if d <= 0:
        return None
    X = Q @ np.array([x, y, d, 1.0])
    return X[:3] / X[3]


def find_board(gray):
    """在校正后的左图里找棋盘内角点（亚像素）。"""
    pattern = (C.BOARD_COLS, C.BOARD_ROWS)
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
    if not ok:
        ok, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return None
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
    return corners.reshape(-1, 2)


def board_lengths(left_rect, disp, Q):
    """用棋盘做精度验证：从视差图恢复角点三维坐标，量出

    - width：一行首尾角点距离，真值 (cols-1)·square
    - height：一列首尾角点距离，真值 (rows-1)·square
    - diag：对角线，真值 sqrt(width²+height²)
    返回 dict(名字 -> (测量 mm, 真值 mm))，以及棋盘中心深度（米），失败返回 None。
    """
    gray = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
    corners = find_board(gray)
    if corners is None:
        return None
    cols, rows, s = C.BOARD_COLS, C.BOARD_ROWS, C.SQUARE_MM
    P = []
    for (x, y) in corners:
        P.append(pixel_to_3d(x, y, sample_disp(disp, x, y), Q))
    if any(p is None for p in P):
        return None
    P = np.array(P).reshape(rows, cols, 3) * 1000.0  # 毫米
    tw, th = (cols - 1) * s, (rows - 1) * s
    res = {
        "width": (float(np.mean([np.linalg.norm(P[r, -1] - P[r, 0]) for r in range(rows)])), tw),
        "height": (float(np.mean([np.linalg.norm(P[-1, c] - P[0, c]) for c in range(cols)])), th),
        "diag": (float(np.linalg.norm(P[-1, -1] - P[0, 0])), float(np.hypot(tw, th))),
    }
    depth = float(np.mean(P[..., 2])) / 1000.0
    return res, depth, corners
