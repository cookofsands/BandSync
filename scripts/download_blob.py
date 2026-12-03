"""Parallel, resumable download of one large file over HTTP ranges.

Large single-stream downloads fail for two reasons: one TCP connection cannot
fill a long-fat pipe, and any interruption restarts the whole transfer.  This
splits the file into fixed chunks, fetches several at a time, and records which
chunks have landed, so a re-run picks up where it stopped instead of starting
over.

    python scripts/download_blob.py --url "https://..." --out D:/downloads/x.tar.gz --workers 8
    python scripts/download_blob.py --url "..." --out ... --md5 12d4f2ec...

Re-running the same command resumes.  Pass --md5 to verify after the fact;
a file that fails the check is not renamed into place.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RETRIES = 5
SUB = 4 << 20  # fetch each chunk in 4 MB pieces so a drop costs little


def probe(url: str, timeout: int) -> int:
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 206:
            raise SystemExit(
                "服务器不支持分片下载（没有返回 206），只能单流下载，本脚本不适用。"
            )
        content_range = response.headers.get("Content-Range", "")
    if "/" not in content_range:
        raise SystemExit("服务器没有给出文件总长度，无法分块。")
    return int(content_range.rsplit("/", 1)[1])


def fetch_range(url: str, start: int, end: int, timeout: int, lock: threading.Lock,
                counter: list[int]) -> bytes:
    want = end - start + 1
    reason = "未知"
    for attempt in range(RETRIES):
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 206:
                    raise SystemExit("分片请求被降级为整包响应，中止。")
                data = response.read()
            with lock:
                counter[0] += len(data)
            if len(data) == want:
                return data
            reason = f"分片不完整 {len(data)}/{want}"
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                raise SystemExit(f"HTTP {exc.code}：链接失效或无权限，重新获取下载地址。") from exc
            reason = f"HTTP {exc.code}"
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            reason = f"{type(exc).__name__}: {exc}"
        time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"读取 {start}-{end} 连续 {RETRIES} 次失败（{reason}）")


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=32 * 2**20, help="每块字节数，默认 32MB")
    parser.add_argument("--md5", help="完成后校验，不符则不落成正式文件")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    size = probe(args.url, args.timeout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    part = args.out.with_name(args.out.name + ".part")
    state_path = args.out.with_name(args.out.name + ".chunks.json")

    chunk_count = (size + args.chunk - 1) // args.chunk
    done: set[int] = set()
    if state_path.exists() and part.exists():
        try:
            saved = json.loads(state_path.read_text())
        except json.JSONDecodeError:
            saved = {}
        if saved.get("size") == size and saved.get("chunk") == args.chunk:
            done = set(saved.get("done", []))
            print(f"检测到未完成的下载：{len(done)}/{chunk_count} 块已完成，继续。", flush=True)
        else:
            print("已有文件与本次参数不匹配，重新开始。", flush=True)
            done = set()

    if not part.exists() or len(done) == 0:
        with part.open("wb") as handle:
            handle.truncate(size)
        done = set()

    pending = [i for i in range(chunk_count) if i not in done]
    print(
        f"文件 {size / 2**30:.2f} GB，{chunk_count} 块 × {args.chunk / 2**20:.0f} MB，"
        f"待下载 {len(pending)} 块，并发 {args.workers}",
        flush=True,
    )

    lock = threading.Lock()
    counter = [0]
    started = time.time()

    def work(index: int) -> int:
        start = index * args.chunk
        end = min(start + args.chunk - 1, size - 1)
        buffer = bytearray()
        cursor = start
        while cursor <= end:
            stop = min(cursor + SUB - 1, end)
            buffer += fetch_range(args.url, cursor, stop, args.timeout, lock, counter)
            cursor = stop + 1
        # Own handle per thread: seeking a shared object across threads races.
        with part.open("r+b") as handle:
            handle.seek(start)
            handle.write(buffer)
        return index

    def save_state() -> None:
        state_path.write_text(json.dumps({"size": size, "chunk": args.chunk,
                                          "done": sorted(done)}))

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(work, index): index for index in pending}
        try:
            for finished, future in enumerate(as_completed(futures), 1):
                done.add(future.result())
                if finished % 4 == 0 or finished == len(pending):
                    save_state()
                    elapsed = max(time.time() - started, 1e-6)
                    rate = counter[0] / elapsed
                    left = (len(pending) - finished) * args.chunk
                    eta = left / rate if rate > 0 else 0
                    print(
                        f"  {finished}/{len(pending)} 块  {rate / 2**20:.1f} MB/s"
                        f"  剩余约 {eta / 60:.0f} 分钟",
                        flush=True,
                    )
        except KeyboardInterrupt:
            save_state()
            print(f"\n已中断，进度存于 {state_path.name}，重跑同一命令继续。", file=sys.stderr)
            return 130

    if len(done) == chunk_count:
        if args.md5:
            print("校验 md5…", flush=True)
            actual = md5_of(part)
            if actual != args.md5:
                print(f"md5 不符：期望 {args.md5}，实际 {actual}", file=sys.stderr)
                print(f"保留 {part}，请重新下载。", file=sys.stderr)
                return 3
            print("md5 一致。")
        part.replace(args.out)
        state_path.unlink(missing_ok=True)
        print(f"完成：{args.out}")
        return 0

    save_state()
    print(f"未完成（{len(done)}/{chunk_count}），重跑同一命令继续。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"\n失败：{exc}", file=sys.stderr)
        raise SystemExit(3) from None
