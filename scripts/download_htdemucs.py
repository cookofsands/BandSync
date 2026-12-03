# scripts/download_htdemucs.py
# 用 MSST 自带的 Demucs Python 包（vendor/msst/lib/demucs）拉取官方权重
# 必须用 MSST 那套 CP3.10 site-packages（vendor/msst/lib）的 import 路径
# 运行：.\.venv\Scripts\python.exe scripts\download_htdemucs.py
#   （虽然当前 venv 是 CP3.13，但脚本里把 vendor/msst/lib/demucs 独立 import，
#    不走 torch，所以能跑。Demucs 的 remote 模块只是拼 URL + httpx download，
#    在 CP3.13 上也能 work。）

import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "vendor" / "msst" / "data" / "pretrain" / "multi_stem_models" / "HTDemucs4_6stems.th"

# Demucs 官方 remote 配置里的 hash（vendor/msst/lib/demucs/remote/htdemucs_6s.yaml: models: ['5c90dfd2']）
MODEL_HASH = "5c90dfd2"

# 优先顺序：官方 Meta 镜像 → 我们能找到的任何一个带权重的 MSST release
URLS = [
    f"https://dl.fbaipublicfiles.com/demucs/htdemucs_6s_{MODEL_HASH}.th",
    f"https://dl.fbaipublicfiles.com/demucs/htdemucs4_6stems_{MODEL_HASH}.th",
    "https://dl.fbaipublicfiles.com/demucs/v4/htdemucs_6s.th",
]

UA = "python-demucs/4.0"


def try_download(url: str, dest: Path) -> bool:
    print(f"[probe] {url}")
    try:
        # 用 GET + 正确 UA 代替 HEAD（dl.fbaipublicfiles.com 挡 HEAD）
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            status = getattr(r, "status", r.getcode())
            total = int(r.headers.get("Content-Length", "0")) or None
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".th.part")
            downloaded = 0
            chunk_size = 1 << 20  # 1 MB
            with open(tmp, "wb") as f:
                while True:
                    chunk = r.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total and downloaded % (chunk_size * 10) == 0:
                        pct = 100.0 * downloaded / total
                        print(f"  ... {downloaded/1024/1024:.1f} MB ({pct:.0f}%)", end="\r")
            os.replace(tmp, dest)
            print(f"\n✔ downloaded {downloaded/1024/1024:.1f} MB → {dest}")
            return True
    except Exception as e:
        print(f"  ❌ {type(e).__name__}: {str(e)[:100]}")
        if dest.exists() and dest.stat().st_size < 1_000_000:
            dest.unlink(missing_ok=True)
        return False


def main():
    if TARGET.is_file() and TARGET.stat().st_size > 100_000_000:
        print(f"权重已存在：{TARGET} ({TARGET.stat().st_size/1024/1024:.1f} MB)")
        return
    for u in URLS:
        if try_download(u, TARGET):
            print(f"\n完成！把它设为 BANDSYNC_DEMUCS_MODEL_PATH={TARGET} 然后开启 Demucs")
            return
    print("\n所有 URL 都失败。手动下载选项：")
    print("  1) 直接 pip install demucs 后用 demucs --name htdemucs_6s --two-stems=vocals audio.mp3")
    print("     它会在 ~/.cache/torch/demucs 里自动拉下权重")
    print("  2) 从 GitHub / HuggingFace 下 HTDemucs4_6stems.th 放到 vendor/msst/data/pretrain/...")
    sys.exit(1)


if __name__ == "__main__":
    main()
