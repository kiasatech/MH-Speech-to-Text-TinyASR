"""Downloadable speech models and the NVIDIA GPU pack.

Whisper's Persian CT2 model is large; TinyASR uses a compact TZF model plus
Silero VAD. Both are stored in the user's local model directory, not in the
installer. Downloads resume where possible and are checked before use. TinyASR
archives are gzip-CRC checked while unpacking and can also be imported from a ZIP.
"""
import gzip
import hashlib
import shutil
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .branding import SITE_MODELS_URL, SITE_RUNTIME_URL
from .paths import FROZEN, GPU_DIR, MODELS_DIR

# what faster-whisper actually reads
REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.json",
                  "preprocessor_config.json")


@dataclass
class ModelInfo:
    id: str
    title: str
    description: str
    repo: str | None       # Hugging Face repository (mirrors); None: only the app's site
    revision: str | None
    files: dict = field(default_factory=dict)  # name -> (size, sha256 or None)
    kind: str = "ct2"      # "ct2", "ggml" or "tinyasr"
    unpack: dict = field(default_factory=dict)  # compressed source name -> installed raw name
    exact_sizes: bool = True  # TinyASR's HF listing reports rounded sizes; gzip CRC verifies its files

    @property
    def size(self) -> int:
        return sum(s or 0 for s, _ in self.files.values())


CATALOG = [
    ModelInfo(
        id="fa-amirmohseni-large-v3",
        title="فارسی دقیق (Whisper large-v3)",
        description="دقیق‌ترین مدل در آزمایش‌ها؛ کلمات محاوره را همان‌طور که گفته می‌شوند می‌نویسد. "
                    "برای کارت گرافیک NVIDIA و پردازنده.",
        repo="AmirMohseni/whisper-large-v3-persian-ct2-int8",
        revision="5f850f99dc4db15a526e42b73027481a9f24327d",
        files={
            "model.bin": (1551326177, "cb84937d374e11a96879f774404cb5c3d5e52b06b145aa9acd7a67c0d193991d"),
            "config.json": (2263, "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
            "tokenizer.json": (3930645, "5c1bf30c9e716e1477bedef846b01be0013daecb89e9e3ef7ab89b23c178df1b"),
            "vocabulary.json": (1068114, "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
            "preprocessor_config.json": (340, "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
        },
    ),
    # the same model for whisper.cpp: AmirMohseni/whisper-large-v3-persian-bf16 (the
    # checkpoint the model above was made from, revision e284f469) converted with
    # tools/convert_ggml.py, then quantized with whisper-quantize q8_0
    ModelInfo(
        id="fa-amirmohseni-large-v3-ggml",
        title="فارسی دقیق برای کارت‌های AMD و Intel",
        description="همان مدل فارسی دقیق، در قالب whisper.cpp؛ روی کارت گرافیک AMD، Intel "
                    "یا NVIDIA کار می‌کند.",
        repo=None,
        revision=None,
        files={
            "ggml-model-q8_0.bin": (1656538283, "4ca860436e2d198dce8298bb63f1b7b26fddee52110fe1b8a80235664ea12c92"),
        },
        kind="ggml",
    ),
]
TINYASR_MODEL = "tinyasr-fa"
TINYASR_INFO = ModelInfo(
    id=TINYASR_MODEL,
    title="TinyASR فارسی",
    description="مدل سبک تشخیص گفتار فارسی از پروژه‌ی TinyASR تلگرام؛ اجرا به‌صورت محلی روی پردازنده.",
    repo="TelegramMessenger/TinyASR",
    revision="444b8ff30da9237f4b0e9532bf483d158dde40cb",
    files={
        "fa.tzf.gz": (35_800_000, None),
        "silero_vad.onnx.gz": (1_940_000, None),
    },
    kind="tinyasr",
    unpack={
        "fa.tzf.gz": "fa.tzf",
        "silero_vad.onnx.gz": "silero_vad.onnx",
    },
    exact_sizes=False,
)
CATALOG.append(TINYASR_INFO)
DEFAULT_MODEL = CATALOG[0].id

TINYASR_MIRRORS = [
    ("Hugging Face", "https://huggingface.co/{repo}/resolve/{revision}/models/{file}"),
    ("hf-mirror", "https://hf-mirror.com/{repo}/resolve/{revision}/models/{file}"),
]

# (name, URL template). Templates use {repo} {revision} {model} {file}.
MIRRORS = ([("سایت برنامه", SITE_MODELS_URL.rstrip("/") + "/{model}/{file}")] if SITE_MODELS_URL else []) + [
    ("Hugging Face", "https://huggingface.co/{repo}/resolve/{revision}/{file}"),
    ("hf-mirror", "https://hf-mirror.com/{repo}/resolve/{revision}/{file}"),
]

# NVIDIA cuBLAS: the two DLLs CTranslate2 loads to run on the GPU (measured: nothing else)
GPU_PACK_TITLE = "شتاب‌دهنده‌ی کارت گرافیک NVIDIA"
GPU_FILES = {
    "cublas64_12.dll": (102518272, "52ce5ba0ec5327d39be6021f0f9362d2ed4d64d7206f9b5afc06398d827b8e82"),
    "cublasLt64_12.dll": (668673536, "71705a7cf0923f4ab034d0d2620bbfc989ff669ac3d79f868b7a7c597ca559c5"),
}
# (name, archive URL, archive size): any zip holding the DLLs works, e.g. NVIDIA's pip wheel
GPU_SOURCES = ([("سایت برنامه", SITE_RUNTIME_URL.rstrip("/") + "/cublas-12.9-win64.zip", 450752886)]
               if SITE_RUNTIME_URL else []) + [
    ("PyPI", "https://files.pythonhosted.org/packages/20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1"
             "a385724393e505ed/nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl", 553162896),
]


def catalog_entry(model_id):
    return next((m for m in CATALOG if m.id == model_id), None)


def model_dir(model_id) -> Path:
    return MODELS_DIR / model_id


def model_kind(model_id) -> str:
    info = catalog_entry(model_id)
    if info:
        return info.kind
    return "ggml" if _ggml_file(model_dir(model_id)) else "ct2"


def _ggml_file(d: Path):
    return next(iter(sorted(d.glob("ggml-*.bin"))), None) if d.is_dir() else None


def model_file(model_id) -> Path:
    """What the engine loads: the folder of a ct2 model, the file of a ggml one."""
    d = model_dir(model_id)
    if model_kind(model_id) == "ggml":
        info = catalog_entry(model_id)
        return d / next(iter(info.files)) if info else _ggml_file(d)
    return d


def is_installed(model_id) -> bool:
    d = model_dir(model_id)
    info = catalog_entry(model_id)
    if info and info.kind == "tinyasr":
        # The recognizer and Silero VAD are required; tinypar is optional.
        return all((d / name).is_file() and (d / name).stat().st_size > 0
                   for name in ("fa.tzf", "silero_vad.onnx"))
    if info:  # a half-copied model file must not count as installed
        return all((d / n).is_file() and (d / n).stat().st_size == s for n, (s, _) in info.files.items())
    return bool(_ggml_file(d)) or all((d / f).is_file() for f in REQUIRED_FILES)


def installed_models():
    if not MODELS_DIR.exists():
        return []
    return sorted(p.name for p in MODELS_DIR.iterdir()
                  if p.is_dir() and not p.name.endswith(".partial") and is_installed(p.name))


def gpu_pack_installed() -> bool:
    if all((GPU_DIR / n).is_file() and (GPU_DIR / n).stat().st_size == s
           for n, (s, _) in GPU_FILES.items()):
        return True
    if not FROZEN:  # from source, pip's nvidia-cublas-cu12 package provides the DLLs
        import site
        return any((Path(sp) / "nvidia" / "cublas" / "bin" / "cublasLt64_12.dll").exists()
                   for sp in site.getsitepackages())
    return False


def size_text(n: int) -> str:
    from .ui.theme import fa
    if n >= 1e9:
        return f"{fa(f'{n / 1e9:.2f}'.rstrip('0').rstrip('.'))} گیگابایت"
    return f"{fa(round(n / 1e6))} مگابایت"


class Cancelled(Exception):
    pass


class DownloadError(Exception):
    pass


def _sha256(path: Path, cancel=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            if cancel and cancel.is_set():
                raise Cancelled()
            h.update(chunk)
    return h.hexdigest()


def _fetch(url, dest: Path, size, on_bytes, cancel):
    """Download into dest, resuming when the server supports Range.

    `size=None` means the remote size is not exact/known: read to EOF and rely
    on the archive's own integrity checks (gzip CRC for TinyASR model files).
    """
    have = dest.stat().st_size if dest.exists() else 0
    if size is not None and have > size:
        dest.unlink()
        have = 0
    for attempt in range(4):
        if size is not None and have == size:
            return
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "MH-Speech-to-Text",
                "Accept-Encoding": "identity",
                **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=30) as resp:
                if have and resp.status != 206:
                    have = 0
                with open(dest, "ab" if have else "wb") as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        if cancel and cancel.is_set():
                            raise Cancelled()
                        out.write(chunk)
                        have += len(chunk)
                        on_bytes(len(chunk))
            if size is not None and have != size:
                raise DownloadError(f"{dest.name}: incomplete ({have}/{size})")
            if size is None and have == 0:
                raise DownloadError(f"{dest.name}: empty download")
            return
        except Cancelled:
            raise
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
            have = dest.stat().st_size if dest.exists() else 0


class _Meter:
    """Turns chunk callbacks into progress(done, total, bytes_per_s, source)."""

    def __init__(self, progress, total, done=0):
        self.progress, self.total, self.done = progress, total, done
        self.started, self.got, self.source = time.monotonic(), 0, ""

    def __call__(self, n):
        self.done += n
        self.got += n
        if self.progress:
            rate = self.got / max(time.monotonic() - self.started, 1e-3)
            self.progress(self.done, self.total, rate, self.source)


def download(info: ModelInfo, mirrors=None, progress=None, cancel=None, log=print):
    """Download a speech model into the models folder. progress(done, total,
    bytes_per_s, source). Raises DownloadError after every mirror failed, or Cancelled."""
    part = MODELS_DIR / f"{info.id}.partial"
    part.mkdir(parents=True, exist_ok=True)
    have = sum(min((part / n).stat().st_size, s) for n, (s, _) in info.files.items() if (part / n).exists())
    meter = _Meter(progress, info.size, have)
    last_error = None
    for name_, template in mirrors or MIRRORS:
        if "{repo}" in template and not info.repo:
            continue
        meter.source = name_
        try:
            for name, (size, _) in info.files.items():
                url = template.format(repo=info.repo, revision=info.revision, model=info.id, file=name)
                _fetch(url, part / name, size if info.exact_sizes else None, meter, cancel)
            break
        except Cancelled:
            raise
        except Exception as e:  # try the next mirror; partial files are kept for resuming
            last_error = e
            log(f"[download] {name_} failed: {e}")
    else:
        raise DownloadError(str(last_error))

    if progress:  # hashing 1.6 GB takes a few seconds: show it isn't stuck
        progress(info.size, info.size, 0.0, meter.source)
    for name, (size, digest) in info.files.items():
        f = part / name
        if (info.exact_sizes and f.stat().st_size != size) or (digest and _sha256(f, cancel) != digest):
            f.unlink(missing_ok=True)
            raise DownloadError(f"{name}: فایل دانلودشده سالم نیست")

    # TinyASR expects uncompressed .tzf / .onnx / .tpar files. Decompress in
    # the staging directory; gzip verifies its CRC before the model is promoted.
    for compressed, raw in info.unpack.items():
        src = part / compressed
        tmp = part / f"{raw}.partial"
        try:
            with gzip.open(src, "rb") as inp, open(tmp, "wb") as out:
                shutil.copyfileobj(inp, out, 8 << 20)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise DownloadError(f"{compressed}: فایل فشرده خراب است ({e})") from e
        if not tmp.is_file() or tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            raise DownloadError(f"{raw}: فایل استخراج‌شده خالی است")
        tmp.replace(part / raw)
        src.unlink(missing_ok=True)

    final = model_dir(info.id)
    if final.exists():
        shutil.rmtree(final)
    part.rename(final)


def download_gpu_pack(sources=None, progress=None, cancel=None, log=print):
    """Download the cuBLAS archive, unpack the two DLLs into GPU_DIR, verify them."""
    GPU_DIR.mkdir(parents=True, exist_ok=True)
    last_error = None
    for name, url, size in sources or GPU_SOURCES:
        archive = GPU_DIR / f"download-{name.encode().hex()[:8]}.partial"
        meter = _Meter(progress, size, archive.stat().st_size if archive.exists() else 0)
        meter.source = name
        try:
            _fetch(url, archive, size, meter, cancel)
            if progress:  # unpacking and checking ~770 MB takes a while
                progress(size, size, 0.0, name)
            _install_gpu_archive(archive, cancel)
            archive.unlink(missing_ok=True)
            return
        except Cancelled:
            raise
        except Exception as e:
            last_error = e
            log(f"[gpu pack] {name} failed: {e}")
            if isinstance(e, (zipfile.BadZipFile, DownloadError)) and archive.exists() \
                    and archive.stat().st_size >= size:
                archive.unlink()  # complete but wrong: don't resume from it
    raise DownloadError(str(last_error))


def _install_gpu_archive(archive: Path, cancel=None):
    """Unpack cuBLAS from any zip (our pack or NVIDIA's wheel) and verify it."""
    with zipfile.ZipFile(archive) as z:
        members = {Path(i.filename).name: i for i in z.infolist() if Path(i.filename).name in GPU_FILES}
        if set(members) != set(GPU_FILES):
            raise DownloadError("فایل‌های شتاب‌دهنده در این بسته پیدا نشد.")
        for name, info in members.items():
            tmp = GPU_DIR / f"{name}.partial"
            with z.open(info) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, 8 << 20)
            size, digest = GPU_FILES[name]
            if tmp.stat().st_size != size or _sha256(tmp, cancel) != digest:
                tmp.unlink(missing_ok=True)
                raise DownloadError(f"{name}: فایل سالم نیست")
            tmp.replace(GPU_DIR / name)


def _zip_names(path: Path):
    with zipfile.ZipFile(path) as z:
        return {Path(n).name for n in z.namelist()}


def _safe_extract_zip(source: Path, dest: Path):
    """Extract a user-selected model archive without allowing path traversal."""
    base = dest.resolve()
    with zipfile.ZipFile(source) as z:
        for member in z.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(base):
                raise DownloadError("فایل ZIP مسیر نامعتبر دارد.")
            z.extract(member, dest)


def _tinyasr_asset(root: Path, names):
    wanted = set(names)
    return next((p for p in sorted(root.rglob("*")) if p.is_file() and p.name in wanted), None)


def _has_tinyasr_bundle(source: Path) -> bool:
    if source.is_dir():
        return bool(_tinyasr_asset(source, {"fa.tzf", "fa.tzf.gz"}) and
                    _tinyasr_asset(source, {"silero_vad.onnx", "silero_vad.onnx.gz"}))
    if source.is_file() and source.suffix.lower() == ".zip":
        try:
            with zipfile.ZipFile(source) as z:
                names = {Path(n).name for n in z.namelist()}
            return bool(names & {"fa.tzf", "fa.tzf.gz"}) and bool(
                names & {"silero_vad.onnx", "silero_vad.onnx.gz"})
        except zipfile.BadZipFile:
            return False
    return False


def _import_tinyasr(source: Path) -> str:
    staging = MODELS_DIR / "tinyasr-import.partial"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        root = source
        if source.is_file():
            _safe_extract_zip(source, staging)
            root = staging
        asr = _tinyasr_asset(root, {"fa.tzf", "fa.tzf.gz"})
        vad = _tinyasr_asset(root, {"silero_vad.onnx", "silero_vad.onnx.gz"})
        para = _tinyasr_asset(root, {"tinypar.tpar", "tinypar.tpar.gz"})
        if not asr or not vad:
            raise DownloadError("برای TinyASR باید fa.tzf و silero_vad.onnx (یا نسخه‌ی gz آن‌ها) در ZIP باشند.")
        target = model_dir(TINYASR_MODEL)
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for src, name in ((asr, "fa.tzf"), (vad, "silero_vad.onnx"), (para, "tinypar.tpar")):
            if src is None:
                continue
            tmp = target / f"{name}.partial"
            if src.suffix.lower() == ".gz":
                with gzip.open(src, "rb") as inp, open(tmp, "wb") as out:
                    shutil.copyfileobj(inp, out, 8 << 20)
            else:
                shutil.copy2(src, tmp)
            if tmp.stat().st_size == 0:
                raise DownloadError(f"{name}: فایل خالی است.")
            tmp.replace(target / name)
        return TINYASR_MODEL
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def import_file(source: Path):
    """Install a Whisper / TinyASR model from a file, folder or ZIP, or the GPU pack."""
    source = Path(source)
    if source.is_file() and source.suffix.lower() in (".zip", ".whl") \
            and set(GPU_FILES) <= _zip_names(source):
        GPU_DIR.mkdir(parents=True, exist_ok=True)
        _install_gpu_archive(source)
        return "gpu", None
    if _has_tinyasr_bundle(source):
        return "model", _import_tinyasr(source)
    if source.is_file() and source.suffix.lower() == ".bin":
        return "model", _import_ggml(source)
    return "model", import_model(source)


def _import_ggml(source: Path, move=False) -> str:
    """Install a whisper.cpp model file (a catalog one is recognised by its size and hash)."""
    size = source.stat().st_size
    info = next((m for m in CATALOG if m.kind == "ggml" and next(iter(m.files.values()))[0] == size), None)
    if info:
        name, (_, digest) = next(iter(info.files.items()))
        if digest and _sha256(source) != digest:
            raise DownloadError(f"{source.name}: فایل مدل سالم نیست")
        model_id = info.id
    else:
        with open(source, "rb") as f:
            if f.read(4) != b"lmgg":  # the GGML magic, little-endian
                raise DownloadError("این فایل، مدل whisper.cpp نیست.")
        model_id = source.stem
        name = source.name if source.name.startswith("ggml-") else f"ggml-{source.name}"
    target = model_dir(model_id)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    tmp = target / f"{name}.partial"
    (shutil.move if move else shutil.copy2)(str(source), tmp)
    tmp.replace(target / name)
    return model_id


def import_model(source: Path) -> str:
    """Install a model from a folder or a .zip. Returns its id."""
    source = Path(source)
    staging = MODELS_DIR / "import.partial"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        if source.is_file() and source.suffix.lower() == ".zip":
            with zipfile.ZipFile(source) as z:
                z.extractall(staging)
            ggml = next(iter(sorted(staging.rglob("ggml-*.bin"))), None)
            if ggml and not any(staging.rglob("model.bin")):
                return _import_ggml(ggml, move=True)
            root = next((p.parent for p in staging.rglob("model.bin")), None)
        else:
            root = source if (source / "model.bin").exists() else next(
                (p.parent for p in source.rglob("model.bin")), None)
            ggml = next(iter(sorted(source.rglob("ggml-*.bin"))), None)
            if root is None and ggml:
                return _import_ggml(ggml)
        if root is None or not all((root / f).is_file() for f in REQUIRED_FILES):
            raise DownloadError("در این مسیر، فایل‌های لازم مدل (model.bin و ...) پیدا نشد.")
        # recognise a catalog model by its file sizes; otherwise use the folder name
        model_id = next((m.id for m in CATALOG if all(
            (root / n).exists() and (root / n).stat().st_size == s for n, (s, _) in m.files.items())),
            root.name if root != staging else "imported-model")
        target = model_dir(model_id)
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for f in REQUIRED_FILES:
            if root.is_relative_to(staging):
                shutil.move(str(root / f), target / f)
            else:
                shutil.copy2(root / f, target / f)
        return model_id
    finally:
        shutil.rmtree(staging, ignore_errors=True)
