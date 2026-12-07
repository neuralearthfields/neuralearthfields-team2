"""Write the submission ZIP with the zlib strategy that packs model.onnx smallest (ideas O16).

On int8 grid tables zlib's default match search wastes bits: Z_RLE or Z_FILTERED give a ZIP about 3 % smaller.
The result is an ordinary deflated ZIP (method 8), written by Python's own zipfile.

Run: python -m overfit.rezip IN.zip|model.onnx OUT.zip
"""

import sys
import zipfile
import zlib
from pathlib import Path

STRATEGIES = {"default": zlib.Z_DEFAULT_STRATEGY, "filtered": zlib.Z_FILTERED, "rle": zlib.Z_RLE}


def _deflate(data, segs):
    """Raw deflate stream: each (strategy, end) segment packed by its own compressor, joined with full flushes."""
    out, start = [], 0
    for j, (name, end) in enumerate(segs):
        c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, STRATEGIES[name])
        out.append(c.compress(data[start:end]))
        out.append(c.flush(zlib.Z_FINISH if j == len(segs) - 1 else zlib.Z_FULL_FLUSH))
        start = end
    return b"".join(out)


def _plan(data, chunk=1 << 16):
    """For each 64 kB chunk the strategy that packs it smallest; equal neighbours are merged into one segment."""
    segs = []
    for i in range(0, len(data), chunk):
        part = data[i:i + chunk]
        best = min(STRATEGIES, key=lambda k: len(_deflate(part, [(k, len(part))])))
        if segs and segs[-1][0] == best:
            segs[-1] = (best, i + len(part))
        else:
            segs.append((best, i + len(part)))
    return segs


class _Ready:
    """Stands in for zipfile's compressor: hands over a deflate stream made beforehand."""

    def __init__(self, stream):
        self.stream = stream

    def compress(self, data):
        return b""

    def flush(self):
        return self.stream


def write_zip(zip_path, onnx_path):
    """Deflated ZIP holding onnx_path as model.onnx, from the smallest of: one strategy for the whole file, or
    the best strategy per section (sparse tables like RLE, dense ones plain Huffman). Returns the choice's name."""
    zip_path, data = Path(zip_path), Path(onnx_path).read_bytes()
    streams = {k: _deflate(data, [(k, len(data))]) for k in STRATEGIES}
    streams["per-section"] = _deflate(data, _plan(data))
    name = min(streams, key=lambda k: len(streams[k]))
    assert zlib.decompress(streams[name], -15) == data
    orig = zipfile._get_compressor  # zipfile has no public way to set the zlib strategy
    zipfile._get_compressor = lambda compress_type, compresslevel=None: _Ready(streams[name])
    try:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(zipfile.ZipInfo("model.onnx", date_time=(2026, 12, 7, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    finally:
        zipfile._get_compressor = orig
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None and z.read("model.onnx") == data, "ZIP does not hold the same model.onnx"
    return name


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if src.suffix == ".zip":
        tmp = dst.with_suffix(".onnx.tmp")
        with zipfile.ZipFile(src) as z:
            tmp.write_bytes(z.read("model.onnx"))
        name = write_zip(dst, tmp)
        tmp.unlink()
    else:
        name = write_zip(dst, src)
    print(f"{dst}: {dst.stat().st_size / 1e6:.6f} MB (zlib strategy {name}; was {src.stat().st_size / 1e6:.6f} MB)")


if __name__ == "__main__":
    main()
