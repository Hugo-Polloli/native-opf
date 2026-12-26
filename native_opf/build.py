# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Compile from source into OPF_BUILD. No Cargo dependencies."""

import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = Path(os.environ.get("OPF_BUILD", ROOT / "build")).resolve()
EXT = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
TARGET_CPU = os.environ.get("OPF_TARGET_CPU", "native").strip() or "native"
FLAGS = [
    "--edition=2021",
    "--crate-type=cdylib",
    "-Copt-level=3",
    f"-Ctarget-cpu={TARGET_CPU}",
    "-Ccodegen-units=1",
]


def sha(path):
    data = path.read_bytes()
    if path.suffix in (".py", ".rs", ".toml", ".ps1", ".jl"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def build(sources):
    BIN.mkdir(parents=True, exist_ok=True)
    records = {
        "compiler": subprocess.check_output(["rustc", "-Vv"], text=True),
        "target_cpu": TARGET_CPU,
        "flags": FLAGS,
    }
    for src in sources:
        lib = BIN / f"{src.stem}.{EXT}"
        records[src.name] = sha(src)
        subprocess.run(["rustc", *FLAGS, src, "-o", lib], check=True)
        records[lib.name] = sha(lib)
    (BIN / "build.json").write_text(json.dumps(records, indent=2))


def check(source, lib):
    meta = json.loads((BIN / "build.json").read_text())
    path = BIN / f"{source.stem}.{EXT}"
    if (
        meta.get("target_cpu") != TARGET_CPU
        or meta["flags"] != FLAGS
        or sha(source) != meta[source.name]
        or sha(path) != meta[path.name]
    ):
        raise RuntimeError(f"Stale {source.name}, rebuild")
    if os.name == "nt":
        buf = ct.create_unicode_buffer(32768)
        if not ct.windll.kernel32.GetModuleFileNameW(
            ct.c_void_p(lib._handle), buf, len(buf)
        ) or not path.samefile(buf.value):
            raise RuntimeError("Unexpected DLL path")


if __name__ == "__main__":
    build([ROOT / "solver.rs"])
