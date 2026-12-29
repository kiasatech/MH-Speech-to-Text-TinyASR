"""Build TinyASR's C API as a Windows DLL for ctypes.

Upstream currently declares rlib + staticlib. This local build adds cdylib,
which exports the same documented C API without changing the upstream sources.
Requires Git, Rust stable (edition 2024), and the MSVC C++ build tools.
"""
import ctypes
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "build_cache" / "tinyasr-source"
OUT = ROOT / "build_cache" / "tinyasr"
DLL = OUT / "tinyasr.dll"
REPO = "https://github.com/dkaraush/tinyasr.git"
# Reviewed upstream commit (C API v10; do not build floating main).
COMMIT = "70dc7786290e6481693242ab9f296b6e446576e1"


def run(args, cwd=None):
    print(">", " ".join(map(str, args)), flush=True)
    subprocess.run([str(x) for x in args], cwd=cwd, check=True)


def main():
    if sys.platform != "win32":
        raise SystemExit("TinyASR DLL build must run on Windows.")
    if not shutil.which("cargo") or not shutil.which("rustc"):
        raise SystemExit("Rust/Cargo not found. Install Rust stable with rustup, then reopen PowerShell.")
    rust = subprocess.check_output(["rustc", "--version"], text=True).strip()
    match = re.search(r"rustc (\d+)\.(\d+)", rust)
    if not match or tuple(map(int, match.groups())) < (1, 87):
        raise SystemExit(f"TinyASR requires Rust 1.87 or newer; found: {rust}")
    if not shutil.which("git"):
        raise SystemExit("Git not found. Install Git for Windows, then reopen PowerShell.")
    if not (SRC / ".git").exists():
        shutil.rmtree(SRC, ignore_errors=True)
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, SRC])
    # Pin the native runtime to the exact source revision whose C API was checked.
    run(["git", "fetch", "--depth", "1", "origin", COMMIT], cwd=SRC)
    run(["git", "reset", "--hard", "FETCH_HEAD"], cwd=SRC)
    run(["git", "sparse-checkout", "set", "src", "include", "Cargo.toml", "README.md", "LICENSE"], cwd=SRC)
    cargo = SRC / "Cargo.toml"
    text = cargo.read_text(encoding="utf-8")
    if '"cdylib"' not in text:
        old = 'crate-type = ["rlib", "staticlib"]'
        if old not in text:
            raise SystemExit("Unexpected TinyASR Cargo.toml: crate-type declaration not found.")
        cargo.write_text(text.replace(old, 'crate-type = ["rlib", "staticlib", "cdylib"]'), encoding="utf-8")
    run(["cargo", "build", "--release", "--features", "c-api"], cwd=SRC)
    built = SRC / "target" / "release" / "tinyasr.dll"
    if not built.is_file():
        raise SystemExit(f"Build finished but DLL was not found: {built}")
    OUT.mkdir(parents=True, exist_ok=True)
    lib = ctypes.CDLL(str(built))
    lib.tinyasr_version.argtypes = []
    lib.tinyasr_version.restype = ctypes.c_uint32
    version = lib.tinyasr_version()
    if version != 10:
        raise SystemExit(f"This MH adapter requires TinyASR C API 10; built library reports {version}.")
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, DLL)
    print(f"TinyASR DLL ready: {DLL} ({DLL.stat().st_size / 1e6:.1f} MB; C API {version})")


if __name__ == "__main__":
    main()
