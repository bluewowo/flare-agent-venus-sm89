import argparse
import ctypes as ct
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MIB = 1 << 20
ALIGN_MIB = 2


def _load_libzstd():
    for name in ("libzstd.so.1", "libzstd.so"):
        try:
            lib = ct.CDLL(name)
            lib.ZSTD_decompress.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
            lib.ZSTD_decompress.restype = ct.c_size_t
            return lib
        except OSError:
            continue
    raise RuntimeError("libzstd.so.1 not found; install libzstd (e.g. apt install libzstd1)")


def decompress_zstd(raw: bytes, decoded_nbytes: int) -> bytes:
    z = _load_libzstd()
    buf = ct.create_string_buffer(decoded_nbytes)
    n = z.ZSTD_decompress(buf, decoded_nbytes, raw, len(raw))
    if n != decoded_nbytes:
        raise RuntimeError(f"zstd decompress failed: got {n}, expected {decoded_nbytes}")
    return buf.raw


def load_proto_modules(proto_dir: Path | None = None):
    """Read the checkout's descriptors without importing generated files from a shared cache."""
    from types import SimpleNamespace
    from google.protobuf import descriptor_pb2, message_factory

    directory = (proto_dir or Path(__file__).resolve().parents[1] / "proto").resolve()
    protoc = shutil.which("protoc")
    if not protoc:
        raise RuntimeError("Install protobuf-compiler to read the core schema")
    with tempfile.TemporaryDirectory(prefix="flare-proto-") as tmp:
        out = Path(tmp) / "schema.pb"
        subprocess.run([protoc, "--experimental_allow_proto3_optional", f"-I{directory}",
                        f"--descriptor_set_out={out}", "runtime_core.proto", "core.proto"],
                       check=True, cwd=directory)
        schema = descriptor_pb2.FileDescriptorSet.FromString(out.read_bytes())
    messages = message_factory.GetMessages(schema.file)
    return tuple(SimpleNamespace(**{name.removeprefix(prefix): cls for name, cls in messages.items()
                                    if name.startswith(prefix)})
                 for prefix in ("flare.core.", "flare.runtime."))
