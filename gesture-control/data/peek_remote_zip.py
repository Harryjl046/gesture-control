"""Inspect a remote zip without downloading it: fetch the tail (central directory) with curl,
parse it offline, then fetch a few small text files by offset.
Usage: python peek_remote_zip.py <url> [tail_mb]
"""
import collections
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

EOCD_SIG, EOCD64_SIG, CD_SIG, LFH_SIG = b"PK\x05\x06", b"PK\x06\x06", b"PK\x01\x02", b"PK\x03\x04"


def curl_range(url, range_str, out):
    subprocess.run(["curl", "-sL", "-r", range_str, "-o", str(out), "--max-time", "300", url], check=True)
    return Path(out).read_bytes()


def remote_size(url):
    out = subprocess.run(
        ["curl", "-sIL", url], capture_output=True, text=True, check=True
    ).stdout
    sizes = [int(l.split(":", 1)[1]) for l in out.splitlines() if l.lower().startswith("content-length")]
    return sizes[-1]


def parse_central_directory(tail: bytes, total: int):
    eocd = tail.rfind(EOCD_SIG)
    eocd64 = tail.rfind(EOCD64_SIG)
    if eocd64 >= 0:
        cd_size, cd_offset = struct.unpack_from("<QQ", tail, eocd64 + 40)
        n_entries = struct.unpack_from("<Q", tail, eocd64 + 32)[0]
    else:
        n_entries, cd_size, cd_offset = struct.unpack_from("<HII", tail, eocd + 10)
    tail_start = total - len(tail)
    cd_start = cd_offset - tail_start
    if cd_start < 0:
        raise SystemExit(f"central directory ({cd_size/1e6:.1f} MB) does not fit in tail; increase tail_mb")
    pos, entries = cd_start, []
    for _ in range(n_entries):
        if tail[pos:pos + 4] != CD_SIG:
            raise SystemExit(f"bad CD signature at {pos}")
        (_, _, _, method, _, _, _, comp_size, uncomp_size, name_len, extra_len, comment_len,
         _, _, _, lfh_offset) = struct.unpack_from("<HHHHHHIIIHHHHHII", tail, pos + 4)
        name = tail[pos + 46:pos + 46 + name_len].decode("utf-8", "replace")
        if 0xFFFFFFFF in (comp_size, uncomp_size, lfh_offset):
            ex = tail[pos + 46 + name_len:pos + 46 + name_len + extra_len]
            o = 0
            while o + 4 <= len(ex):
                eid, esz = struct.unpack_from("<HH", ex, o)
                if eid == 0x0001:
                    f = o + 4
                    if uncomp_size == 0xFFFFFFFF:
                        uncomp_size = struct.unpack_from("<Q", ex, f)[0]; f += 8
                    if comp_size == 0xFFFFFFFF:
                        comp_size = struct.unpack_from("<Q", ex, f)[0]; f += 8
                    if lfh_offset == 0xFFFFFFFF:
                        lfh_offset = struct.unpack_from("<Q", ex, f)[0]
                    break
                o += 4 + esz
        entries.append((name, method, comp_size, uncomp_size, lfh_offset))
        pos += 46 + name_len + extra_len + comment_len
    return entries


def fetch_member(url, total, method, comp_size, lfh_offset):
    with tempfile.NamedTemporaryFile(delete=False) as f:
        out = f.name
    buf = curl_range(url, f"{lfh_offset}-{min(lfh_offset + 30 + 512 + comp_size + 64, total) - 1}", out)
    Path(out).unlink()
    if buf[:4] != LFH_SIG:
        raise SystemExit("bad local header")
    name_len, extra_len = struct.unpack_from("<HH", buf, 26)
    data = buf[30 + name_len + extra_len:30 + name_len + extra_len + comp_size]
    return zlib.decompressobj(-15).decompress(data) if method == 8 else data


def main(url, tail_mb=64):
    total = remote_size(url)
    print(f"zip size: {total / 1e9:.2f} GB")
    with tempfile.NamedTemporaryFile(delete=False) as f:
        tail_path = f.name
    tail = curl_range(url, f"-{tail_mb * 1024 * 1024}", tail_path)
    Path(tail_path).unlink()
    entries = parse_central_directory(tail, total)
    files = [e for e in entries if not e[0].endswith("/")]
    print(f"entries: {len(entries)}  files: {len(files)}  uncompressed: {sum(e[3] for e in files) / 1e9:.2f} GB")

    def show(title, counter):
        print(f"\n== {title} ==")
        for k, v in counter.most_common():
            print(f"  {k or '<root>'}: {v}")

    show("top-level", collections.Counter(e[0].split("/")[0] for e in files))
    show("per-directory file counts", collections.Counter(e[0].rsplit("/", 1)[0] if "/" in e[0] else "" for e in files))
    show("extensions", collections.Counter(e[0].rsplit(".", 1)[-1].lower() if "." in e[0].split("/")[-1] else "" for e in files))

    print("\n== sample paths per 2-level dir ==")
    seen = collections.defaultdict(list)
    for e in files:
        key = "/".join(e[0].split("/")[:2])
        if len(seen[key]) < 2:
            seen[key].append(f"{e[0]}  ({e[3]} B)")
    for k, v in seen.items():
        for s in v:
            print("  " + s)

    print("\n== small text files (yaml/txt/json <5KB, first 4) ==")
    small = [e for e in files if e[0].lower().endswith((".yaml", ".yml", ".txt", ".json", ".md")) and e[3] < 5000]
    for name, method, comp_size, _, lfh in small[:4]:
        print(f"--- {name} ---")
        print(fetch_member(url, total, method, comp_size, lfh).decode("utf-8", "replace"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64)
