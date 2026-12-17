"""Fetch ONLY the iSign clips we need, without joining or extracting the whole 58 GB zip.

The iSign videos are one big zip file cut into two parts on Hugging Face:
    iSign-videos_v1.1_part_aa  +  iSign-videos_v1.1_part_ab   ==  iSign-videos_v1.1.zip
A zip file keeps a "table of contents" (the central directory) at its END. Each entry says
where its file starts (byte offset) and how many bytes it has. So we can:
    1. treat the two parts as ONE virtual file (byte offset -> which part, where in it),
    2. read the table of contents from the end of part_ab,
    3. fetch just the bytes of the clips we want.

Plan A (default): the parts stay on Hugging Face; every read is an HTTP "Range" request
                  (asks the server for bytes a..b only). Needs `hf auth login` (gated repo).
Plan B (--parts-dir DIR): the two parts were downloaded to DIR; same code, local reads.

Resume: a clip that is already in --out with the right size is skipped, and each clip is
written to "<name>.part" first and renamed only when complete (zipfile checks the CRC).

Usage (from the repo root):
    python -m tools.isign_fetch_clips --list-only            # read the table of contents, report sizes
    python -m tools.isign_fetch_clips --limit 5              # test on 5 clips, report speed
    python -m tools.isign_fetch_clips --workers 8            # more parallel requests (default 4)
    python -m tools.isign_fetch_clips                        # all kept clips (manifest exclude == False)
    python -m tools.isign_fetch_clips --verify               # CRC-check saved clips, delete bad ones
    python -m tools.isign_fetch_clips --parts-dir data/raw/isign_parts   # Plan B
"""
import argparse
import io
import json
import logging
import shutil
import threading
import time
import zipfile
import zlib
from pathlib import Path

import pandas as pd

REPO_ID = "Exploration-Lab/iSign"
PARTS = ["iSign-videos_v1.1_part_aa", "iSign-videos_v1.1_part_ab"]
MANIFEST = Path("data/raw/isign_fs/manifest.csv")
OUT_DIR = Path("data/raw/isign_fs/videos")
INDEX_CACHE = Path("data/raw/isign_fs/zip_index.json")
LOG_FILE = Path("logs/isign_fs_download.log")
SUMMARY = Path("results/isign_fs/fetch_summary.json")
MIN_FREE_GB = 15.0

log = logging.getLogger("isign_fetch")


# ---------------------------------------------------------------------------
# Byte sources: one part file, read either over HTTP or from local disk
# ---------------------------------------------------------------------------
class HttpPart:
    """One remote file on the Hugging Face Hub, read with HTTP Range requests."""

    def __init__(self, filename: str):
        import httpx
        from huggingface_hub import get_token, hf_hub_url, get_hf_file_metadata

        self.url = hf_hub_url(REPO_ID, filename, repo_type="dataset")
        token = get_token()
        if token is None:
            raise SystemExit("No Hugging Face token: run `hf auth login` first (gated repo).")
        self.headers = {"Authorization": f"Bearer {token}"}
        self.size = get_hf_file_metadata(self.url, token=token).size
        self.client = httpx.Client(follow_redirects=True, timeout=120.0)
        self.bytes_fetched = 0

    def read_range(self, start: int, length: int) -> bytes:
        """Return bytes [start, start+length) of this part; retries on network errors."""
        end = start + length - 1
        for attempt in range(6):
            try:
                r = self.client.get(self.url, headers={**self.headers, "Range": f"bytes={start}-{end}"})
                if r.status_code != 206:
                    raise IOError(f"expected HTTP 206 (partial content), got {r.status_code}")
                data = r.content
                if len(data) != length:
                    raise IOError(f"short read: got {len(data)} of {length} bytes")
                self.bytes_fetched += len(data)
                return data
            except Exception as e:       # network hiccup: wait and retry
                wait = 2 ** attempt
                log.warning("range %d-%d failed (%s); retry in %ds", start, end, e, wait)
                time.sleep(wait)
        raise IOError(f"giving up on range {start}-{end} of {self.url}")


class LocalPart:
    """One part file on local disk (Plan B)."""

    def __init__(self, path: Path):
        self.path = path
        self.size = path.stat().st_size
        self.f = open(path, "rb")
        self.bytes_fetched = 0

    def read_range(self, start: int, length: int) -> bytes:
        self.f.seek(start)
        data = self.f.read(length)
        self.bytes_fetched += len(data)
        return data


class JoinedParts(io.RawIOBase):
    """Seekable read-only file that makes several parts look like one file (no copy).

    Reads that are not in the small cache fetch at least `min_fetch` bytes, so the many
    tiny reads that zipfile makes do not each become a network request.
    `prefetch(offset, length)` loads one whole clip with a single request.
    """

    def __init__(self, parts, min_fetch: int = 256 * 1024):
        self.parts = parts
        self.starts = []                       # virtual offset where each part begins
        pos = 0
        for p in parts:
            self.starts.append(pos)
            pos += p.size
        self.total = pos
        self.pos = 0
        self.min_fetch = min_fetch
        self.cache_start, self.cache = 0, b""

    # --- io.RawIOBase interface ---
    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.total + offset
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.total - self.pos)
        if n <= 0:
            return 0
        cache_end = self.cache_start + len(self.cache)
        if self.cache_start <= self.pos < cache_end:
            # Serve what the cache has (a "short read" is allowed for raw files), so a
            # big buffered read after prefetch() does not trigger a second request.
            n = min(n, cache_end - self.pos)
        else:
            self._fill(self.pos, max(n, self.min_fetch))
            n = min(n, len(self.cache))
        i = self.pos - self.cache_start
        buf[:n] = self.cache[i:i + n]
        self.pos += n
        return n

    # --- helpers ---
    def prefetch(self, offset: int, length: int) -> None:
        """Load [offset, offset+length) into the cache with as few requests as possible."""
        self._fill(offset, length)

    def _fill(self, offset: int, length: int) -> None:
        length = min(length, self.total - offset)
        chunks, pos, left = [], offset, length
        while left > 0:                        # a range may cross the part boundary
            k = max(i for i, s in enumerate(self.starts) if s <= pos)
            in_part = pos - self.starts[k]
            take = min(left, self.parts[k].size - in_part)
            chunks.append(self.parts[k].read_range(in_part, take))
            pos += take
            left -= take
        self.cache_start, self.cache = offset, b"".join(chunks)

    def bytes_fetched(self) -> int:
        return sum(p.bytes_fetched for p in self.parts)


# ---------------------------------------------------------------------------
def open_zip(parts_dir):
    """Open the virtual joined zip (Plan A: HTTP, Plan B: local parts)."""
    if parts_dir:
        parts = [LocalPart(Path(parts_dir) / name) for name in PARTS]
    else:
        parts = [HttpPart(name) for name in PARTS]
    joined = JoinedParts(parts)
    t0 = time.time()
    zf = zipfile.ZipFile(io.BufferedReader(joined, buffer_size=1 << 20))
    log.info("zip opened: %d entries, %.1f GB, table of contents read in %.1fs (%.1f MB fetched)",
             len(zf.infolist()), joined.total / 1e9, time.time() - t0, joined.bytes_fetched() / 1e6)
    return zf, joined


def clip_key(name: str) -> str:
    """Zip member name -> clip uid ('some/dir/abc--3.mp4' -> 'abc--3')."""
    return Path(name).stem


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def verify_clips(uids, members) -> None:
    """Check every saved clip against the CRC32 stored in the zip; delete bad ones.

    A deleted clip is fetched again by the next normal run (resume skips only good files).
    """
    good = bad = absent = 0
    for uid in uids:
        info = members[uid]
        out = OUT_DIR / f"{uid}{Path(info.filename).suffix}"
        if not out.exists():
            absent += 1
            continue
        crc = 0
        with open(out, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                crc = zlib.crc32(chunk, crc)
        if crc == info.CRC and out.stat().st_size == info.file_size:
            good += 1
        else:
            bad += 1
            log.warning("bad clip (CRC/size mismatch), deleted: %s", out.name)
            out.unlink()
    for tmp in OUT_DIR.glob("*.part"):      # unfinished writes from a stopped run
        tmp.unlink()
    log.info("verify: %d good, %d bad (deleted), %d not downloaded yet", good, bad, absent)


def main(args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()])
    logging.getLogger("httpx").setLevel(logging.WARNING)   # do not log signed download URLs

    man = pd.read_csv(MANIFEST)
    wanted = man.loc[~man["exclude"], "clip_uid"].astype(str).tolist()
    log.info("manifest: %d clips, %d kept after leak check", len(man), len(wanted))

    zf, joined = open_zip(args.parts_dir)
    members = {}
    for info in zf.infolist():
        if not info.is_dir():
            members.setdefault(clip_key(info.filename), info)
    found = [u for u in wanted if u in members]
    missing = [u for u in wanted if u not in members]
    need_bytes = sum(members[u].compress_size for u in found)
    log.info("in zip: %d of %d wanted clips (%d missing); their size: %.2f GB",
             len(found), len(wanted), len(missing), need_bytes / 1e9)
    example_names = [i.filename for i in zf.infolist()[:5]]
    log.info("example member names: %s", example_names)
    INDEX_CACHE.write_text(json.dumps({"n_entries": len(zf.infolist()), "examples": example_names,
                                       "missing": missing}, indent=1))
    summary = {"clips_wanted": len(wanted), "clips_in_zip": len(found), "clips_missing": len(missing),
               "bytes_needed": need_bytes, "zip_total_bytes": joined.total}
    if args.verify:
        verify_clips(found, members)
        return
    if args.list_only:
        print(json.dumps(summary, indent=2))
        return

    todo = found[: args.limit] if args.limit else found
    stats = {"done": 0, "failed": 0, "skipped": 0, "got": 0, "seen": 0, "stop": False, "fetched": 0}
    lock = threading.Lock()
    t0 = time.time()
    total_bytes = sum(members[u].compress_size for u in todo)

    def worker(my_uids, wzf, wjoined):
        """Fetch a share of the clips with this worker's own zip reader (not thread-safe)."""
        for uid in my_uids:
            if stats["stop"]:
                break
            info = members[uid]
            out = OUT_DIR / f"{uid}{Path(info.filename).suffix}"
            if out.exists() and out.stat().st_size == info.file_size:
                with lock:
                    stats["skipped"] += 1
                    stats["seen"] += 1
                continue
            if free_gb(OUT_DIR) < MIN_FREE_GB:
                log.error("free disk below %.0f GB, stopping", MIN_FREE_GB)
                stats["stop"] = True
                break
            tmp = out.with_suffix(out.suffix + ".part")
            try:
                # one request for the whole entry: local header (30 B + name + extra) + data
                wjoined.prefetch(info.header_offset, 30 + len(info.filename) + 1024 + info.compress_size)
                with wzf.open(info.filename) as src, open(tmp, "wb") as dst:  # zipfile checks the CRC
                    shutil.copyfileobj(src, dst)
                tmp.rename(out)
            except Exception as e:   # e.g. network down: log it, skip this clip, keep going
                log.error("clip %s failed: %s", uid, e)
                tmp.unlink(missing_ok=True)
                with lock:
                    stats["failed"] += 1
                    stats["seen"] += 1
                continue
            with lock:
                stats["done"] += 1
                stats["seen"] += 1
                stats["got"] += info.compress_size
                if stats["done"] % 100 == 0 or stats["seen"] == len(todo) or args.limit:
                    el = time.time() - t0
                    rate = stats["got"] / max(el, 1e-6)
                    left = total_bytes - stats["got"]
                    log.info("%d/%d clips | %.2f GB | %.2f MB/s | ETA %.1f min",
                             stats["seen"], len(todo), stats["got"] / 1e9, rate / 1e6,
                             left / max(rate, 1) / 60)
        with lock:
            stats["fetched"] += wjoined.bytes_fetched()

    # worker 0 reuses the zip opened above; the others open their own reader
    readers = [(zf, joined)] + [open_zip(args.parts_dir) for _ in range(args.workers - 1)]
    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(todo[w::args.workers], *readers[w]))
               for w in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    done, skipped, got = stats["done"], stats["skipped"], stats["got"]
    el = time.time() - t0
    summary.update({"clips_downloaded_now": done, "clips_already_there": skipped,
                    "clips_failed": stats["failed"],
                    "seconds": round(el, 1), "mb_per_s": round(got / max(el, 1e-6) / 1e6, 2),
                    "bytes_fetched_total": stats["fetched"], "workers": args.workers,
                    "mode": "local parts" if args.parts_dir else "http range"})
    if not args.limit:
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    log.info("finished: %s", json.dumps(summary))
    have = done + skipped
    if have < len(todo):
        log.warning("INCOMPLETE: %d of %d clips on disk; run the same command again to fetch the rest",
                    have, len(todo))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts-dir", default=None, help="Plan B: folder with the 2 part files")
    parser.add_argument("--limit", type=int, default=None, help="only the first N clips (test)")
    parser.add_argument("--workers", type=int, default=4, help="parallel download threads")
    parser.add_argument("--verify", action="store_true",
                        help="check saved clips against the zip CRC, delete bad ones")
    parser.add_argument("--list-only", action="store_true", help="read the table of contents only")
    main(parser.parse_args())
