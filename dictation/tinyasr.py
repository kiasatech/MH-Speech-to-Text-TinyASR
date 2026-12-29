"""TinyASR C-API adapter used by the existing MH dictation engine.

The upstream library is Rust. The Windows build script adds the `cdylib`
crate type so its stable C API can be called with ctypes; no extra Python
runtime package is required in the installed application.
"""
import ctypes
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 16_000  # TinyASR C API accepts mono float32 at 16 kHz.


@dataclass
class Result:
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    mode: str = "tinyasr"


def _library_path() -> Path:
    roots = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    project = Path(__file__).resolve().parents[1]
    roots.extend((project / "build_cache" / "tinyasr", project))
    for root in roots:
        candidate = root / "tinyasr.dll"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("tinyasr.dll پیدا نشد؛ بسته‌ی ویندوزی باید با موتور TinyASR ساخته شود.")


class TinyASRDecoder:
    def __init__(self, model_dir: Path, threads=None):
        self.model_dir = Path(model_dir)
        self.lib_path = _library_path()
        # Keep the DLL directory registered for Windows dependency lookup.
        self._dll_dir = os.add_dll_directory(str(self.lib_path.parent)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(str(self.lib_path))  # C API uses the cdecl ABI
        self._declare_api()
        self.models = None
        asr = self.model_dir / "fa.tzf"
        vad = self.model_dir / "silero_vad.onnx"
        if not asr.is_file() or not vad.is_file():
            raise FileNotFoundError("فایل‌های fa.tzf و silero_vad.onnx برای TinyASR نصب نشده‌اند.")
        err = ctypes.create_string_buffer(2048)
        self.models = self.lib.tinyasr_load_file(self._path_bytes(asr), self._path_bytes(vad), err, len(err))
        if not self.models:
            raise RuntimeError(err.value.decode("utf-8", "replace") or "TinyASR model load failed")
        self.lib.tinyasr_set_threads(self.models, ctypes.c_uint32(threads or min(4, max(1, os.cpu_count() or 1))))
        para = self.model_dir / "tinypar.tpar"
        if para.is_file():
            para_err = ctypes.create_string_buffer(1024)
            if not self.lib.tinyasr_set_para_file(self.models, self._path_bytes(para), para_err, len(para_err)):
                print("[tinyasr] optional paragraph model not loaded:", para_err.value.decode("utf-8", "replace"), flush=True)

    @staticmethod
    def _path_bytes(path: Path) -> bytes:
        # The C API explicitly expects NUL-terminated UTF-8 paths.
        return str(path.resolve()).encode("utf-8")

    def _declare_api(self):
        lib = self.lib
        lib.tinyasr_version.argtypes = []
        lib.tinyasr_version.restype = ctypes.c_uint32
        lib.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p,
                                          ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_set_threads.restype = None
        lib.tinyasr_set_para_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                              ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_set_para_file.restype = ctypes.c_int
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_free.restype = None
        lib.tinyasr_file_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32,
                                         ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_set_context.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                                 ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float]
        lib.tinyasr_file_set_context.restype = None
        lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        lib.tinyasr_file_push.restype = None
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_finish.restype = None
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_void_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_free.restype = None
        version = lib.tinyasr_version()
        if version != 10:
            raise RuntimeError(f"نسخه‌ی C API موتور TinyASR با این اتصال سازگار نیست ({version})؛ نسخه‌ی ۱۰ لازم است.")

    def warm_up(self):
        # The native model is fully initialized by tinyasr_load_file. Run a
        # short silence through the same file path so the first dictation is
        # not responsible for lazy initialization.
        self.transcribe(np.zeros(int(0.35 * SR), dtype=np.float32), beam_size=1)

    @staticmethod
    def _join_words(words, out):
        for word in words:
            token = word.get("text", "")
            if not token:
                continue
            if out and not word.get("join", False):
                out.append(" ")
            out.append(token)

    def transcribe(self, audio: np.ndarray, prompt_text=None, beam_size=4, fast=True,
                   context_audio=None, context_text=None) -> Result:
        samples = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if not samples.size:
            return Result("")
        err = ctypes.create_string_buffer(2048)
        file_obj = self.lib.tinyasr_file_new(self.models, b"fa", ctypes.c_uint32(max(1, min(4, beam_size))),
                                             err, len(err))
        if not file_obj:
            raise RuntimeError(err.value.decode("utf-8", "replace") or "TinyASR session creation failed")
        try:
            context = " ".join(x for x in (prompt_text or "", context_text or "") if x).strip()
            if context:
                encoded = context.encode("utf-8")
                self.lib.tinyasr_file_set_context(file_obj, None, encoded, None, ctypes.c_float(1.5))
            ptr = samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self.lib.tinyasr_file_push(file_obj, ptr, ctypes.c_size_t(samples.size))
            self.lib.tinyasr_file_finish(file_obj)
            out = []
            while True:
                item = self.lib.tinyasr_file_next(file_obj)
                if not item:
                    break
                payload = ctypes.string_at(item).decode("utf-8", "replace")
                for words in json.loads(payload):
                    if isinstance(words, dict):
                        words = [words]
                    self._join_words(words, out)
            return Result("".join(out).strip())
        finally:
            self.lib.tinyasr_file_free(file_obj)

    def close(self):
        if self.models:
            self.lib.tinyasr_free(self.models)
            self.models = None
        if self._dll_dir:
            self._dll_dir.close()
            self._dll_dir = None
