"""Unit tests for the iSign clip tools (no network, no real data)."""
import io
import zipfile

from tools.isign_fetch_clips import JoinedParts, clip_key
from tools.isign_fs_manifest import source_of


class BytesPart:
    """In-memory stand-in for one part file."""

    def __init__(self, data: bytes):
        self.data, self.size, self.bytes_fetched = data, len(data), 0

    def read_range(self, start, length):
        self.bytes_fetched += length
        return self.data[start:start + length]


def make_split_zip(cut):
    """Build a zip with 3 members (stored and deflated), cut into 2 parts at byte `cut`."""
    buf = io.BytesIO()
    files = {"videos/a--1.mp4": b"A" * 5000, "videos/b--2.mp4": bytes(range(256)) * 40,
             "videos/c-3.mp4": b"xyz" * 3000}
    with zipfile.ZipFile(buf, "w") as zf:
        for i, (name, data) in enumerate(files.items()):
            zf.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED if i % 2 else zipfile.ZIP_STORED)
    raw = buf.getvalue()
    return [BytesPart(raw[:cut]), BytesPart(raw[cut:])], files


def test_joined_parts_reads_zip_across_the_boundary():
    """Every cut point (incl. inside a member and inside the central directory) must work."""
    total = len(make_split_zip(1)[0][0].data) + len(make_split_zip(1)[0][1].data)
    for cut in (1, 100, 5003, total // 2, total - 30, total - 1):
        parts, files = make_split_zip(cut)
        joined = JoinedParts(parts, min_fetch=64)
        with zipfile.ZipFile(io.BufferedReader(joined, buffer_size=128)) as zf:
            for info in zf.infolist():
                joined.prefetch(info.header_offset, 30 + len(info.filename) + 1024 + info.compress_size)
                assert zf.read(info) == files[info.filename]   # zipfile also checks the CRC


def test_clip_key_and_source():
    assert clip_key("iSign-videos_v1.1/-02o_0vVwzI--11.mp4") == "-02o_0vVwzI--11"
    assert source_of("-02o_0vVwzI--11") == "-02o_0vVwzI"
    assert source_of("1782bea75c7d-41") == "1782bea75c7d"
