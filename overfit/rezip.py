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


def write_zip(zip_path, onnx_path):
    """Deflated ZIP holding onnx_path as model.onnx; tries each strategy and keeps the smallest. Returns its name."""
    zip_path, data = Path(zip_path), Path(onnx_path).read_bytes()
    size = lambda s: len((c := zlib.compressobj(9, zlib.DEFLATED, -15, 9, s)).compress(data) + c.flush())
    name = min(STRATEGIES, key=lambda k: size(STRATEGIES[k]))
    orig = zipfile._get_compressor  # zipfile has no public way to set the zlib strategy
    zipfile._get_compressor = lambda compress_type, compresslevel=None: zlib.compressobj(
        9, zlib.DEFLATED, -15, 9, STRATEGIES[name])
    try:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(zipfile.ZipInfo("model.onnx", date_time=(2026, 12, 7, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    finally:
        zipfile._get_compressor = orig
    with zipfile.ZipFile(zip_path) as z:
        assert z.read("model.onnx") == data, "ZIP does not hold the same model.onnx"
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
