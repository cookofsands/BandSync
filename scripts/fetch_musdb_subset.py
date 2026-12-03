"""Fetch only a few tracks out of the remote musdb18hq.zip, over HTTP ranges.

Downloading all 22.7 GB to obtain ~700 MB of test audio is not worth it when
the link to Zenodo runs at tens of KB/s.  A zip is random-accessible: the
central directory at the tail lists every member's compressed byte range, so
the bytes we want can be pulled individually with ``Range`` requests and the
rest never touched.

    python scripts/fetch_musdb_subset.py --cookie "zenodo_session=..." \
        --out D:/datasets/MUSDB18-HQ --limit 10

    # list what the archive contains without downloading audio
    python scripts/fetch_musdb_subset.py --cookie ... --list

Each member is CRC-checked against the value stored in the central directory,
so a truncated range or a proxy that ignores ``Range`` fails loudly instead of
producing a half-written wav that quietly poisons every later measurement.

Stdlib only, no extra dependencies.
"""

from __future__ import annotations

import argparse
import http.client
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

DEFAULT_URL = "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1"

# Fetch in pieces so a mid-stream drop only costs one piece.  A single 50 MB
# Range request over a flaky link fails whole; 4 MB pieces make the retry cheap.
CHUNK = 4 << 20
RETRIES = 5

EOCD_SIG = b"PK\x05\x06"
ZIP64_LOCATOR_SIG = b"PK\x06\x07"
ZIP64_EOCD_SIG = b"PK\x06\x06"
CENTRAL_SIG = b"PK\x01\x02"


class RangeUnsupported(RuntimeError):
    pass


@dataclass
class Entry:
    name: str
    method: int
    crc: int
    comp_size: int
    uncomp_size: int
    header_offset: int


class RemoteZip:
    """Minimal read-only zip reader backed by HTTP range requests."""

    def __init__(self, url: str, cookie: str | None = None, timeout: int = 60):
        self.url = url
        self.timeout = timeout
        self.headers = {"User-Agent": "BandSync-fetch/1.0"}
        if cookie:
            self.headers["Cookie"] = cookie
        self.bytes_downloaded = 0
        self._lock = threading.Lock()
        self.size = self._probe()

    # -- transport ---------------------------------------------------------

    def _probe(self) -> int:
        request = urllib.request.Request(self.url, headers={**self.headers, "Range": "bytes=0-0"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                status = response.status
                content_range = response.headers.get("Content-Range", "")
        except urllib.error.HTTPError as exc:
            raise SystemExit(self._explain_http(exc)) from exc

        if status != 206 or "/" not in content_range:
            raise RangeUnsupported(
                "服务器没有返回 206 Content-Range，说明它不支持分片下载，"
                "只能整包下载（用浏览器或 aria2c）。"
            )
        self.bytes_downloaded += 1
        return int(content_range.rsplit("/", 1)[1])

    def read(self, start: int, end: int) -> bytes:
        """Inclusive byte range, fetched in resilient chunks."""
        if end >= self.size:
            end = self.size - 1
        if start > end:
            raise RuntimeError(f"越界读取 {start}-{end}，文件只有 {self.size} 字节")
        out = bytearray()
        cursor = start
        while cursor <= end:
            stop = min(cursor + CHUNK - 1, end)
            out += self._read_once(cursor, stop)
            cursor = stop + 1
        return bytes(out)

    def _read_once(self, start: int, end: int) -> bytes:
        want = end - start + 1
        reason = "未知"
        for attempt in range(RETRIES):
            request = urllib.request.Request(
                self.url,
                headers={**self.headers, "Range": f"bytes={start}-{end}"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    if response.status != 206:
                        raise RangeUnsupported("分片请求被降级为整包响应，中止以免下载 22.7GB。")
                    data = response.read()
                with self._lock:
                    self.bytes_downloaded += len(data)
                if len(data) == want:
                    return data
                reason = f"分片不完整 {len(data)}/{want} 字节"
            except urllib.error.HTTPError as exc:
                # Auth and missing-file errors will not fix themselves; retrying
                # only delays the real message.
                if exc.code in (401, 403, 404):
                    raise SystemExit(self._explain_http(exc)) from exc
                reason = f"HTTP {exc.code}"
            except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
                # A connection cut mid-stream surfaces as IncompleteRead, which
                # is neither URLError nor OSError and would otherwise escape.
                reason = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2**attempt, 8))
        raise RuntimeError(
            f"读取 {start}-{end} 连续 {RETRIES} 次失败（{reason}）。"
            "链路不稳，可减小并发重试：--workers 1"
        )

    @staticmethod
    def _explain_http(exc: urllib.error.HTTPError) -> str:
        if exc.code in (401, 403):
            return (
                "HTTP 403/401：这个记录是限制访问的，需要先在 Zenodo 上申请并被批准，"
                "再把登录后的 Cookie 传进来（浏览器 F12 → Network → 复制请求头里的 Cookie）。"
            )
        if exc.code == 404:
            return "HTTP 404：URL 不对，确认记录号与文件名。"
        return f"HTTP {exc.code}: {exc.reason}"

    # -- zip structure -----------------------------------------------------

    def _find_eocd(self) -> tuple[int, int, int]:
        tail_len = min(self.size, 1 << 17)
        tail = self.read(self.size - tail_len, self.size - 1)
        pos = tail.rfind(EOCD_SIG)
        if pos < 0:
            raise RuntimeError("找不到 zip 尾部目录（EOCD），文件可能不完整或不是 zip")

        entries, cd_size, cd_offset = struct.unpack_from("<HII", tail, pos + 10)

        # zip64 kicks in above 4 GB / 65535 entries, which this archive is.
        if 0xFFFFFFFF in (cd_size, cd_offset) or entries == 0xFFFF:
            locator_pos = tail.rfind(ZIP64_LOCATOR_SIG, 0, pos)
            if locator_pos < 0:
                raise RuntimeError("缺少 zip64 locator")
            zip64_eocd_offset = struct.unpack_from("<Q", tail, locator_pos + 8)[0]
            record = self.read(zip64_eocd_offset, zip64_eocd_offset + 55)
            if record[:4] != ZIP64_EOCD_SIG:
                raise RuntimeError("zip64 EOCD 签名不符")
            entries = struct.unpack_from("<Q", record, 32)[0]
            cd_size = struct.unpack_from("<Q", record, 40)[0]
            cd_offset = struct.unpack_from("<Q", record, 48)[0]

        return entries, cd_size, cd_offset

    def entries(self) -> list[Entry]:
        count, cd_size, cd_offset = self._find_eocd()
        raw = self.read(cd_offset, cd_offset + cd_size - 1)

        out: list[Entry] = []
        cursor = 0
        while cursor < len(raw) and raw[cursor : cursor + 4] == CENTRAL_SIG:
            (method,) = struct.unpack_from("<H", raw, cursor + 10)
            (crc,) = struct.unpack_from("<I", raw, cursor + 16)
            comp, uncomp = struct.unpack_from("<II", raw, cursor + 20)
            name_len, extra_len, comment_len = struct.unpack_from("<HHH", raw, cursor + 28)
            (offset,) = struct.unpack_from("<I", raw, cursor + 42)
            name = raw[cursor + 46 : cursor + 46 + name_len].decode("utf-8", "replace")
            extra = raw[cursor + 46 + name_len : cursor + 46 + name_len + extra_len]

            # zip64 extra field only carries the members that overflowed,
            # in a fixed order: uncompressed, compressed, offset, disk.
            if 0xFFFFFFFF in (comp, uncomp, offset):
                walk = 0
                while walk + 4 <= len(extra):
                    tag, length = struct.unpack_from("<HH", extra, walk)
                    if tag != 0x0001:
                        walk += 4 + length
                        continue
                    body = extra[walk + 4 : walk + 4 + length]
                    slot = 0
                    if uncomp == 0xFFFFFFFF:
                        (uncomp,) = struct.unpack_from("<Q", body, slot)
                        slot += 8
                    if comp == 0xFFFFFFFF:
                        (comp,) = struct.unpack_from("<Q", body, slot)
                        slot += 8
                    if offset == 0xFFFFFFFF:
                        (offset,) = struct.unpack_from("<Q", body, slot)
                        slot += 8
                    break

            out.append(Entry(name, method, crc, comp, uncomp, offset))
            cursor += 46 + name_len + extra_len + comment_len

        if len(out) != count:
            print(f"警告：目录声明 {count} 项，实际解析 {len(out)} 项", file=sys.stderr)
        return out

    def extract(self, entry: Entry) -> bytes:
        header = self.read(entry.header_offset, entry.header_offset + 29)
        name_len, extra_len = struct.unpack_from("<HH", header, 26)
        data_start = entry.header_offset + 30 + name_len + extra_len
        payload = self.read(data_start, data_start + entry.comp_size - 1)

        if entry.method == 0:
            data = payload
        elif entry.method == 8:
            data = zlib.decompress(payload, -15)
        else:
            raise RuntimeError(f"{entry.name}: 不支持的压缩方式 {entry.method}")

        if len(data) != entry.uncomp_size:
            raise RuntimeError(
                f"{entry.name}: 解压后 {len(data)} 字节，目录声明 {entry.uncomp_size}"
            )
        if zlib.crc32(data) & 0xFFFFFFFF != entry.crc:
            raise RuntimeError(f"{entry.name}: CRC 校验失败，数据在传输中损坏")
        return data


def _relative(name: str) -> PurePosixPath:
    """Locate the split folder, with or without a wrapper dir.

    Seen both layouts: ``musdb18hq/test/X/drums.wav`` and ``test/X/drums.wav``.
    Returning a path that starts at ``train``/``test`` keeps the callers'
    ``parts[0] != "test"`` filter valid for both.
    """
    parts = PurePosixPath(name).parts
    for index, part in enumerate(parts[:2]):
        if part in ("train", "test"):
            return PurePosixPath(*parts[index:])
    return PurePosixPath(name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--cookie", help="Zenodo 登录后的 Cookie 串；限制记录必需")
    parser.add_argument("--out", type=Path, help="输出目录，生成 <out>/test/")
    parser.add_argument("--stems", default="drums,bass", help="要取出的 stem，逗号分隔或 all")
    parser.add_argument("--limit", type=int, help="只取前 N 首")
    parser.add_argument("--tracks", help="只取名字包含该子串的曲目")
    parser.add_argument("--list", action="store_true", help="只列出目录内容，不下载音频")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="并发连接数。国际链路下单条 TCP 吃不满带宽，开 4-8 条通常快数倍",
    )
    args = parser.parse_args()

    if not args.list and args.out is None:
        parser.error("需要 --out（或用 --list 只看目录）")

    archive = RemoteZip(args.url, args.cookie)
    print(f"远端大小 {archive.size / 2**30:.2f} GB", flush=True)
    entries = archive.entries()
    print(f"目录项 {len(entries)} 个（已读 {archive.bytes_downloaded / 1024:.0f} KB）", flush=True)

    if args.list:
        stems = None if args.stems.lower() == "all" else {s.strip() for s in args.stems.split(",")}
        shown = 0
        for entry in entries:
            rel = _relative(entry.name)
            if len(rel.parts) < 3 or rel.parts[0] != "test":
                continue
            if stems and rel.stem not in stems:
                continue
            print(f"  {rel}  {entry.uncomp_size / 2**20:.1f} MB")
            shown += 1
        print(f"共 {shown} 个匹配项")
        return 0

    stems = None if args.stems.lower() == "all" else {s.strip() for s in args.stems.split(",")}
    wanted: list[tuple[Entry, PurePosixPath]] = []
    for entry in entries:
        rel = _relative(entry.name)
        if len(rel.parts) < 3 or rel.parts[0] != "test":
            continue
        if stems and rel.stem not in stems:
            continue
        if args.tracks and args.tracks.lower() not in rel.parent.name.lower():
            continue
        wanted.append((entry, rel))

    if not wanted:
        print("没有匹配的文件，确认 --stems / --tracks", file=sys.stderr)
        return 4

    tracks = sorted({rel.parent.name for _, rel in wanted})
    if args.limit:
        keep = set(tracks[: args.limit])
        wanted = [(e, rel) for e, rel in wanted if rel.parent.name in keep]
        tracks = sorted(keep)

    total = sum(e.uncomp_size for e, _ in wanted)
    line = f"目标 {len(tracks)} 首曲目 / {len(wanted)} 个文件 / {total / 2**20:.1f} MB"
    if 0 < total < archive.size:
        line += f"（整包 {archive.size / 2**30:.1f} GB 的 {total / archive.size * 100:.0f}%）"
    print(line, flush=True)

    todo: list[tuple[Entry, PurePosixPath, Path]] = []
    for entry, rel in wanted:
        dest = args.out / rel
        if dest.exists() and not args.overwrite:
            continue
        todo.append((entry, rel, dest))

    if len(todo) < len(wanted):
        print(f"已有 {len(wanted) - len(todo)} 个文件，跳过（--overwrite 可强制重下）", flush=True)

    def fetch_one(item: tuple[Entry, PurePosixPath, Path]) -> PurePosixPath:
        entry, rel, dest = item
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Write to .part and rename only after the CRC check passes, so an
        # interrupted run never leaves a truncated file that a re-run skips.
        temp = dest.with_name(dest.name + ".part")
        temp.write_bytes(archive.extract(entry))
        temp.replace(dest)
        return rel

    done = len(wanted) - len(todo)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(fetch_one, item) for item in todo]
        for future in as_completed(futures):
            rel = future.result()
            done += 1
            print(
                f"  [{done}/{len(wanted)}] {rel.parent.name} / {rel.name}"
                f"  累计 {archive.bytes_downloaded / 2**20:.0f} MB",
                flush=True,
            )

    print(f"完成：{len(tracks)} 首，位于 {args.out / 'test'}")
    print(f"总计只拉取 {archive.bytes_downloaded / 2**20:.0f} MB")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RangeUnsupported, RuntimeError) as exc:
        print(f"\n失败：{exc}", file=sys.stderr)
        raise SystemExit(3) from None
