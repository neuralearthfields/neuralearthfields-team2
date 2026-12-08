"""Write the submission ZIP with the zlib strategy that packs model.onnx smallest (ideas O16).

On int8 grid tables zlib's default match search wastes bits: Z_RLE or Z_FILTERED give a ZIP about 3 % smaller.
The result is an ordinary deflated ZIP (method 8), written by Python's own zipfile.

Run: python -m overfit.rezip IN.zip|model.onnx OUT.zip [--layout]   (--layout: also store tables column by column where smaller)
--zopfli: also try the zopfli deflate (needs the zopfli package: uv run --with zopfli python -m overfit.rezip ...).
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


def write_zip(zip_path, onnx_path, zopfli=False):
    """Deflated ZIP holding onnx_path as model.onnx, from the smallest of: one strategy for the whole file, or
    the best strategy per section (sparse tables like RLE, dense ones plain Huffman). Returns the choice's name."""
    zip_path, data = Path(zip_path), Path(onnx_path).read_bytes()
    streams = {k: _deflate(data, [(k, len(data))]) for k in STRATEGIES}
    streams["per-section"] = _deflate(data, _plan(data))
    if zopfli:  # optional package (uv run --with zopfli): a slower, exhaustive deflate, about 0.5 % smaller
        import zopfli.zlib as zz
        streams["zopfli"] = zz.compress(data, numiterations=60, blocksplittingmax=0)[2:-4]  # drop the zlib wrapper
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


def best_layout(path):
    """Rewrite model.onnx in place: an int8 table is stored column by column when that packs smaller (deflate then
    uses one Huffman code per column), and read back with a Transpose. Same values. Returns how many were changed."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(path)
    inits = {t.name: t for t in m.graph.initializer}
    size = lambda b: min(len(_deflate(b, [(k, len(b))])) for k in STRATEGIES)
    changed = 0
    for node in list(m.graph.node):
        if node.op_type != "DequantizeLinear" or node.input[0] not in inits:
            continue
        axis = [a for a in node.attribute if a.name == "axis"]
        q = numpy_helper.to_array(inits[node.input[0]])
        if q.ndim != 2 or not axis or axis[0].i != 1:
            continue
        qt = np.ascontiguousarray(q.T)
        if size(qt.tobytes()) >= size(q.tobytes()):
            continue
        m.graph.initializer.remove(inits[node.input[0]])
        m.graph.initializer.append(numpy_helper.from_array(qt, node.input[0]))
        axis[0].i = 0
        out = node.output[0]
        node.output[0] = out + "_cm"
        m.graph.node.insert(list(m.graph.node).index(node) + 1, helper.make_node("Transpose", [out + "_cm"], [out], perm=[1, 0]))
        changed += 1
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return changed


def main():
    layout, zopfli = "--layout" in sys.argv, "--zopfli" in sys.argv
    src, dst = (Path(a) for a in sys.argv[1:] if not a.startswith("--"))
    if src.suffix == ".zip" or layout:
        tmp = dst.with_suffix(".onnx.tmp")
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                tmp.write_bytes(z.read("model.onnx"))
        else:
            tmp.write_bytes(src.read_bytes())
        if layout:
            print(f"tables stored column by column: {best_layout(tmp)}")
        name = write_zip(dst, tmp, zopfli)
        tmp.unlink()
    else:
        name = write_zip(dst, src, zopfli)
    print(f"{dst}: {dst.stat().st_size / 1e6:.6f} MB (zlib strategy {name}; was {src.stat().st_size / 1e6:.6f} MB)")


if __name__ == "__main__":
    main()
