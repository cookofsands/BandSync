"""Extract only what the offset-recovery validation needs from musdb18hq.zip.

The full archive is 22.7 GB and expands to roughly the same size again, but
``validate_offset_recovery.py`` only reads ``drums.wav`` and ``bass.wav`` from
the 50 test tracks.  Extracting the whole thing to reach ~4 GB of useful audio
is a poor trade on a laptop disk, so this streams members straight out of the
zip and skips everything else.

    python scripts/extract_musdb_test.py --zip D:/downloads/musdb18hq.zip \
        --out D:/datasets/MUSDB18-HQ

    # need the mixtures too, e.g. to exercise the mono pipeline
    python scripts/extract_musdb_test.py --zip ... --out ... --stems all

The resulting layout is ``<out>/test/<Artist - Title>/{drums,bass}.wav``, which
is what the validator expects.  Nothing is decompressed to a temp file first:
each member is copied from the zip stream to its destination, so peak disk use
stays close to the final size instead of doubling.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

# Published md5 for musdb18hq.zip on Zenodo record 3338373.
EXPECTED_MD5 = "12d4f2ecd55245a4688754dd76363103"

DEFAULT_STEMS = ("drums", "bass")


def _md5(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _select(
    members: list[zipfile.ZipInfo], stems: set[str] | None
) -> list[tuple[zipfile.ZipInfo, PurePosixPath]]:
    """Return (member, relative destination) for test-set wavs we want.

    ``stems=None`` means every stem.  The archive has been seen both with and
    without a wrapper folder (``musdb18hq/test/...`` vs ``test/...``), so the
    split name is located rather than assumed to be at a fixed depth.
    """
    picked: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
    for member in members:
        if member.is_dir():
            continue
        parts = PurePosixPath(member.filename).parts
        base = 0
        if parts[0] not in ("train", "test"):
            base = 1
        if len(parts) < base + 3 or parts[base] != "test":
            continue
        if stems is not None and PurePosixPath(parts[-1]).stem not in stems:
            continue
        picked.append((member, PurePosixPath(*parts[base:])))
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True, help="musdb18hq.zip")
    parser.add_argument("--out", type=Path, required=True, help="目标目录，生成 <out>/test/")
    parser.add_argument(
        "--stems",
        default=",".join(DEFAULT_STEMS),
        help="要解出的 stem，逗号分隔；用 all 表示全部",
    )
    parser.add_argument("--verify-md5", action="store_true", help="解压前校验整个 zip 的 md5（数分钟）")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的同名文件")
    args = parser.parse_args()

    if not args.zip.is_file():
        print(f"找不到 {args.zip}", file=sys.stderr)
        return 2

    if args.verify_md5:
        print(f"校验 md5（{args.zip.stat().st_size / 2**30:.1f} GB，需要几分钟）…", flush=True)
        actual = _md5(args.zip)
        if actual != EXPECTED_MD5:
            print(f"md5 不符：期望 {EXPECTED_MD5}，实际 {actual}", file=sys.stderr)
            print("压缩包可能下载不完整，建议重新下载。", file=sys.stderr)
            return 3
        print("md5 一致。")

    stems = None if args.stems.strip().lower() == "all" else {
        s.strip() for s in args.stems.split(",") if s.strip()
    }

    with zipfile.ZipFile(args.zip) as archive:
        picked = _select(archive.infolist(), stems)
        if not picked:
            print("zip 里没有找到 test/ 下的目标文件，确认下载的是 MUSDB18-HQ 而不是别的包。", file=sys.stderr)
            return 4

        total = sum(m.file_size for m, _ in picked)
        print(f"将解出 {len(picked)} 个文件，共 {total / 2**30:.2f} GB → {args.out}", flush=True)

        written = 0
        for member, rel in picked:
            dest = args.out / rel
            if dest.exists() and not args.overwrite:
                written += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Stream out of the archive: a 3-minute stereo wav is ~60 MB and
            # read() on every member would spike memory for no reason.
            with archive.open(member) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            written += 1
            if written % 25 == 0 or written == len(picked):
                print(f"  {written}/{len(picked)}", flush=True)

    tracks = len({rel.parent for _, rel in picked})
    print(f"完成：{tracks} 首曲目，{written} 个文件，位于 {args.out / 'test'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
