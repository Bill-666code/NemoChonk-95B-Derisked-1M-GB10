"""Rebuild the single-GB10 checkpoint from pinned upstream shards. No GPU needed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "nvfp4": ("sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4", "5d2bd225d8166ca954b4a6f949d3394c51673505"),
    "derisked": ("Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked", "d778d18a20a1c8c082427f0445f3b0d8a32ecd5b"),
}
CHUNK = 8 << 20


def manifest(name):
    lines = (ROOT / (name + ".sha256")).read_text().splitlines()
    return {filename: checksum for checksum, filename in (line.split() for line in lines)}


def check(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}: {actual}")


def fetch(name, path):
    from huggingface_hub import snapshot_download
    repo, revision = SOURCES[name]
    snapshot_download(repo_id=repo, revision=revision, local_dir=path,
                      allow_patterns=list(manifest(name)), max_workers=4)


def index(directory, shards):
    table = {}
    for name in shards:
        if not name.endswith(".safetensors"):
            continue
        path = directory / name
        with path.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            if not 0 < size < 100_000_000:
                raise ValueError(f"Invalid header in {name}")
            header = json.loads(f.read(size))
        payload = path.stat().st_size - 8 - size
        for key, item in header.items():
            if key == "__metadata__":
                continue
            a, b = item["data_offsets"]
            if key in table or not 0 <= a < b <= payload:
                raise ValueError(f"Invalid tensor {key}")
            table[key] = (path, 8 + size + a, b - a, item["dtype"], item["shape"])
    return table


def transfer(stream, n, emit):
    while n:
        block = stream.read(min(n, CHUNK))
        if not block:
            raise EOFError(stream.name)
        emit(block)
        n -= len(block)


def overlay(base, replacements, sources, emit):
    """Keep the exact base header and replace only known tensor byte ranges."""
    pos = 0
    with base.open("rb") as f:
        for offset, length, src, start in sorted(replacements):
            if offset < pos:
                raise ValueError("Overlapping ranges")
            transfer(f, offset - pos, emit)
            sources[src].seek(start)
            transfer(sources[src], length, emit)
            pos = offset + length
            f.seek(pos)
        transfer(f, base.stat().st_size - pos, emit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta", action="store_true", help="use the verified 95-tensor local archive instead of the full Derisked shards")
    parser.add_argument("--download", action="store_true", help="download pinned files into work/")
    parser.add_argument("--verify-only", action="store_true", help="check existing output against measured hashes")
    parser.add_argument("--dry-run", action="store_true", help="hash the rebuilt stream without writing the output")
    parser.add_argument("--nvfp4", type=Path, default=Path("work/nvfp4"))
    parser.add_argument("--derisked", type=Path, default=Path("work/derisked"))
    parser.add_argument("--output", type=Path, default=Path("model"))
    args = parser.parse_args()
    expected = manifest("model")
    if args.verify_only:
        for name, digest in expected.items():
            check(args.output / name, digest)
            print(name, "OK", flush=True)
        return
    derisked_files = manifest("derisked")
    if args.delta:
        if args.download:
            parser.error("--delta uses pre-staged local files only")
        derisked_files = {
            "derisk-delta.safetensors": "24365d4451a63da11e0db6ca43e18338711a4a2bb7797428f4d256060977ce05",
            "LICENSE.md": expected["LICENSE.md"],
        }
    for group in SOURCES:
        directory = getattr(args, group)
        if args.download:
            fetch(group, directory)
        for name, digest in (derisked_files if group == "derisked" else manifest(group)).items():
            check(directory / name, digest)
    base = index(args.nvfp4, manifest("nvfp4"))
    src = index(args.derisked, derisked_files)
    changes = json.loads((ROOT / "nonexpert-diff.json").read_text())
    if len(base) != 90557 or len(changes) != 95 or sum(k.endswith(".weight") for k in changes) != 68:
        raise ValueError("Unexpected tensor count")
    plan = {}
    for key, shard in changes.items():
        if ".experts." in key or base[key][0].name != shard or src[key][2:] != base[key][2:]:
            raise ValueError(f"Layout mismatch: {key}")
        plan.setdefault(shard, []).append((base[key][1], base[key][2], src[key][0], src[key][1]))
    if not args.dry_run:
        args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        inputs = {p: stack.enter_context(p.open("rb")) for p in {src[k][0] for k in changes}}
        for name, digest in expected.items():
            dest = args.output / name
            if not args.dry_run and dest.exists():
                check(dest, digest)
                print(name, "already verified", flush=True)
                continue
            h = hashlib.sha256()
            origin = (args.derisked if name == "LICENSE.md" else args.nvfp4) / name
            tmp = None
            try:
                if not args.dry_run:
                    tmp = tempfile.NamedTemporaryFile(dir=args.output, suffix=".part", delete=False)

                def emit(data):
                    h.update(data)
                    if tmp is not None:
                        tmp.write(data)

                overlay(origin, plan.get(name, []), inputs, emit)
                if h.hexdigest() != digest:
                    raise ValueError(f"Reconstruction mismatch for {name}")
                if tmp is not None:
                    tmp.close()
                    os.link(tmp.name, dest)
                print(name, "OK", flush=True)
            finally:
                if tmp is not None:
                    tmp.close()
                    Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
