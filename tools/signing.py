from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path
def _load_libzstd():
    for name in ("libzstd.so.1", "libzstd.so"):
        try:
            lib = ct.CDLL(name)
            lib.ZSTD_compressBound.argtypes = [ct.c_size_t]
            lib.ZSTD_compressBound.restype = ct.c_size_t
            lib.ZSTD_compress.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
            lib.ZSTD_compress.restype = ct.c_size_t
            return lib
        except OSError:
            continue
    raise RuntimeError("libzstd.so.1 not found")


def compress_zstd(data: bytes, level: int = 5) -> bytes:
    z = _load_libzstd()
    bound = z.ZSTD_compressBound(len(data))
    tmp = ct.create_string_buffer(bound)
    n = z.ZSTD_compress(tmp, bound, data, len(data), level)
    if not (0 < n <= bound):
        raise RuntimeError(f"zstd compress failed: n={n}, bound={bound}")
    return tmp.raw[:n]


def digest(x: bytes) -> bytes:
    return hashlib.sha256(x).digest()


def pack_u32(i: int) -> bytes:
    return struct.pack("<I", i)


def sig_msg(m, kind: int, rank: int, body: bytes) -> bytes:
    fields = [
        b"flare-package-signature-v5",
        pack_u32(2),
        m.core_id,
        m.signer,
        pack_u32(kind),
        pack_u32(0),
        pack_u32(rank),
        body,
    ]
    return b"".join(struct.pack("<Q", len(x)) + x for x in fields)


def write_st(path: Path, head: dict, offset: int, body: bytes):
    header = json.dumps(head, separators=(",", ":")).encode()
    if len(header) > offset - 8:
        raise RuntimeError(f"Header grew beyond reserved offset in {path}")
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", offset - 8))
        fp.write(header.ljust(offset - 8))
        fp.write(body)
    path.chmod(0o444)
