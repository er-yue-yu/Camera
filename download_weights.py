"""下载 RAFT-Stereo 预训练权重到 weights/（只做推理，不训练）。

用法：python download_weights.py            # 默认下载 middlebury（精度）+ realtime（实时）
      python download_weights.py eth3d      # 也可以指定其他模型
国内网络优先走 hf-mirror.com 镜像，失败再试 huggingface.co。
"""
import sys
import urllib.request

import config as C

MIRRORS = [
    "https://hf-mirror.com/shriarul5273/RAFT-Stereo/resolve/main/{}",
    "https://huggingface.co/shriarul5273/RAFT-Stereo/resolve/main/{}",
]
FILES = {"middlebury": "raftstereo-middlebury.pth", "realtime": "raftstereo-realtime.pth",
         "eth3d": "raftstereo-eth3d.pth"}


def fetch(fname):
    dst = C.WEIGHTS_DIR / fname
    if dst.exists() and dst.stat().st_size > 30_000_000:
        print(f"已存在 {dst.name}")
        return True
    C.WEIGHTS_DIR.mkdir(exist_ok=True)
    for tpl in MIRRORS:
        url = tpl.format(fname)
        try:
            print(f"下载 {url}")

            def hook(b, bs, total):
                if total > 0:
                    print(f"\r  {min(b * bs, total) / 1e6:.1f}/{total / 1e6:.1f} MB", end="")

            urllib.request.urlretrieve(url, dst, hook)
            print()
            if dst.stat().st_size > 30_000_000:
                return True
        except Exception as e:  # 换下一个镜像
            print(f"\n  失败：{e}")
    if dst.exists():
        dst.unlink()
    print(f"❌ {fname} 下载失败。可手动下载官方 models.zip（见 README），解压后把 {fname} 放进 weights/")
    return False


if __name__ == "__main__":
    names = sys.argv[1:] or ["middlebury", "realtime"]
    ok = all(fetch(FILES[n]) for n in names)
    sys.exit(0 if ok else 1)
