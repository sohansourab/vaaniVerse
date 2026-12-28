"""Optional offline speech recognition using TelegramMessenger/TinyASR."""
from __future__ import annotations

import atexit
import ctypes
import gzip
import importlib
import io
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

from core.config import BASE_DIR

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_AUDIO_SECONDS = 120
MAX_MODEL_BYTES = 512 * 1024 * 1024

LANGUAGE_PACKS = {
    "te": ("ta-te-kn-ml",),
    "en": ("en-ru-uk", "en-es-it-pt", "en-fa", "en-km"),
    "hi": ("hi-mr-ur",),
    "ta": ("ta-te-kn-ml",),
    "kn": ("ta-te-kn-ml",),
    "ml": ("ta-te-kn-ml",),
}

SETUP = (
    "Build TinyASR from https://github.com/dkaraush/tinyasr with "
    "`cargo rustc --release --features c-api --crate-type cdylib`, "
    "download the Telugu or English model and silero_vad.onnx from "
    "https://huggingface.co/TelegramMessenger/TinyASR, and set TINYASR_LIBRARY "
    "and TINYASR_MODEL_DIR. See frontend-v2/README.md."
)


class ASRError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _configured_path(name: str, default: Path) -> Path:
    value = os.getenv(name, "").strip()
    path = Path(value).expanduser() if value else default
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def model_directory() -> Path:
    root = _configured_path("TINYASR_MODEL_DIR", BASE_DIR / "data" / "tinyasr")
    if (root / "models").is_dir():
        return root / "models"
    return root


def _library_name() -> str:
    if sys.platform == "win32":
        return "tinyasr.dll"
    if sys.platform == "darwin":
        return "libtinyasr.dylib"
    return "libtinyasr.so"


def find_library() -> Path:
    if os.getenv("TINYASR_LIBRARY", "").strip():
        path = _configured_path("TINYASR_LIBRARY", BASE_DIR)
        if path.is_file():
            return path
        raise ASRError(503, f"The TinyASR library configured by TINYASR_LIBRARY was not found. {SETUP}")
    name = _library_name()
    candidates = [
        BASE_DIR / "data" / "tinyasr" / name,
        BASE_DIR / "data" / "tinyasr" / "target" / "release" / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise ASRError(503, f"TinyASR is not installed locally. {SETUP}")


def _find_file(directory: Path, name: str) -> Path | None:
    for suffix in ("", ".gz"):
        path = directory / f"{name}{suffix}"
        if path.is_file():
            return path
    return None


def _find_pack(directory: Path, language: str) -> Path | None:
    for pack in LANGUAGE_PACKS[language]:
        path = _find_file(directory, f"{pack}.tzf")
        if path:
            return path
    return None


def _read_model(path: Path) -> bytes:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        data = handle.read(MAX_MODEL_BYTES + 1)
    if not data or len(data) > MAX_MODEL_BYTES:
        raise ASRError(503, f"TinyASR model file {path.name} is empty or too large. {SETUP}")
    return data


def _bind(path: Path):
    try:
        lib = ctypes.CDLL(str(path))
        p = ctypes.c_void_p
        u8 = ctypes.POINTER(ctypes.c_uint8)
        f32 = ctypes.POINTER(ctypes.c_float)
        signatures = {
            "tinyasr_version": (ctypes.c_uint32, []),
            "tinyasr_load": (p, [u8, ctypes.c_size_t, u8, ctypes.c_size_t, p, ctypes.c_size_t]),
            "tinyasr_free": (None, [p]),
            "tinyasr_set_threads": (None, [p, ctypes.c_uint32]),
            "tinyasr_file_new": (p, [p, ctypes.c_char_p, ctypes.c_uint32, p, ctypes.c_size_t]),
            "tinyasr_file_push": (None, [p, f32, ctypes.c_size_t]),
            "tinyasr_file_finish": (None, [p]),
            "tinyasr_file_next": (ctypes.c_char_p, [p]),
            "tinyasr_file_free": (None, [p]),
        }
        for name, (restype, argtypes) in signatures.items():
            function = getattr(lib, name)
            function.restype = restype
            function.argtypes = argtypes
        version = lib.tinyasr_version()
        if version != 10:
            raise ASRError(503, f"Unsupported TinyASR API version {version}; version 10 is required. {SETUP}")
        return lib
    except ASRError:
        raise
    except (OSError, AttributeError, ValueError) as exc:
        raise ASRError(
            503,
            f"Could not load the TinyASR native library ({type(exc).__name__}). {SETUP}",
        ) from None


def audio_format(data: bytes, filename: str = "", content_type: str = "") -> str:
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return "mp3"
    if data[:4] == b"OggS":
        return "ogg"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "mp4"
    raise ASRError(415, "Unsupported or invalid audio. Upload a WAV, WebM, or MP3 file.")


def _resample(samples: np.ndarray, rate: int) -> np.ndarray:
    if rate <= 0:
        raise ASRError(422, "The audio file has an invalid sample rate.")
    samples = np.asarray(samples, dtype=np.float32)
    if rate == SAMPLE_RATE or not len(samples):
        return np.ascontiguousarray(samples)
    try:
        from scipy.signal import resample_poly
        divisor = math.gcd(int(rate), SAMPLE_RATE)
        result = resample_poly(samples, SAMPLE_RATE // divisor, int(rate) // divisor)
    except ImportError:
        count = int(round(len(samples) * SAMPLE_RATE / rate))
        result = np.interp(
            np.arange(count, dtype=np.float64) * rate / SAMPLE_RATE,
            np.arange(len(samples)),
            samples,
        )
    return np.ascontiguousarray(result, dtype=np.float32)


def _decode_wav(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.getnframes()
        if channels < 1 or rate < 1:
            raise ASRError(422, "The WAV file has an invalid audio format.")
        if frames / rate > MAX_AUDIO_SECONDS:
            raise ASRError(413, f"Audio must be {MAX_AUDIO_SECONDS} seconds or shorter.")
        raw = wav.readframes(frames)
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
        samples = values.astype(np.float32) / 8388608
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648
    else:
        raise wave.Error("Unsupported WAV sample width.")
    if len(samples) % channels:
        raise ASRError(422, "The WAV file contains incomplete audio frames.")
    mono = samples.reshape(-1, channels).mean(axis=1) if len(samples) else samples
    return _resample(mono, rate)


def _optional(name: str):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def _decode_ffmpeg(executable: str, data: bytes, kind: str) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="vaaniverse-audio-") as directory:
        source = Path(directory) / f"input.{kind}"
        source.write_bytes(data)
        demuxer = {"wav": "wav", "webm": "matroska", "mp3": "mp3", "ogg": "ogg", "mp4": "mov"}[kind]
        command = [
            executable, "-nostdin", "-v", "error",
            "-protocol_whitelist", "file,pipe",
            "-f", demuxer, "-i", str(source),
            "-t", str(MAX_AUDIO_SECONDS + 1),
            "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "f32le", "pipe:1",
        ]
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        result = subprocess.run(command, capture_output=True, timeout=60, check=False, **options)
        if result.returncode != 0:
            raise ASRError(422, "Could not decode the audio file.")
        return np.frombuffer(result.stdout, dtype="<f4").copy()


def _decode_av(av, data: bytes) -> np.ndarray:
    chunks = []
    count = 0
    with av.open(io.BytesIO(data)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)

        def collect(frames):
            nonlocal count
            for frame in frames:
                array = frame.to_ndarray().reshape(-1).astype(np.float32)
                count += len(array)
                if count > MAX_AUDIO_SECONDS * SAMPLE_RATE:
                    raise ASRError(413, f"Audio must be {MAX_AUDIO_SECONDS} seconds or shorter.")
                chunks.append(array)

        for frame in container.decode(audio=0):
            collect(resampler.resample(frame))
        collect(resampler.resample(None))
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def decode_audio(data: bytes, filename: str = "", content_type: str = "") -> np.ndarray:
    if not data:
        raise ASRError(422, "The audio file is empty.")
    if len(data) > MAX_AUDIO_BYTES:
        raise ASRError(413, "Audio uploads must be 20 MB or smaller.")
    kind = audio_format(data, filename, content_type)
    samples = None
    try:
        if kind == "wav":
            try:
                samples = _decode_wav(data)
            except (wave.Error, EOFError):
                samples = None
        if samples is None:
            ffmpeg = shutil.which("ffmpeg")
            av = _optional("av")
            soundfile = _optional("soundfile")
            if ffmpeg:
                samples = _decode_ffmpeg(ffmpeg, data, kind)
            elif av is not None:
                samples = _decode_av(av, data)
            elif soundfile is not None and kind in {"wav", "mp3", "ogg"}:
                audio, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
                if len(audio) / rate > MAX_AUDIO_SECONDS:
                    raise ASRError(413, f"Audio must be {MAX_AUDIO_SECONDS} seconds or shorter.")
                samples = _resample(audio.mean(axis=1), rate)
            else:
                raise ASRError(
                    415,
                    f"Cannot decode {kind.upper()} audio locally. Install FFmpeg or PyAV "
                    "(`pip install av`), or upload a PCM WAV file.",
                )
    except ASRError:
        raise
    except subprocess.TimeoutExpired:
        raise ASRError(422, "Decoding the audio file timed out.") from None
    except Exception:
        raise ASRError(422, "Could not decode the audio file.") from None

    samples = np.ascontiguousarray(samples, dtype=np.float32)
    if not len(samples):
        raise ASRError(422, "The audio file contains no audio samples.")
    if len(samples) > MAX_AUDIO_SECONDS * SAMPLE_RATE:
        raise ASRError(413, f"Audio must be {MAX_AUDIO_SECONDS} seconds or shorter.")
    if not np.isfinite(samples).all():
        raise ASRError(422, "The audio file contains invalid audio samples.")
    return np.clip(samples, -1.0, 1.0)


class TinyASR:
    def __init__(self):
        self._lock = threading.RLock()
        self._lib = None
        self._lib_path: Path | None = None
        self._model = None
        self._model_key = None

    def _library(self):
        path = find_library()
        if self._lib is None or self._lib_path != path:
            lib = _bind(path)
            self._release_model()
            self._lib = lib
            self._lib_path = path
        return self._lib

    def status(self) -> dict:
        try:
            with self._lock:
                self._library()
                directory = model_directory()
                vad = _find_file(directory, "silero_vad.onnx")
                if vad is None:
                    raise ASRError(503, f"TinyASR Silero VAD model is missing. {SETUP}")
                languages = [lang for lang in LANGUAGE_PACKS if _find_pack(directory, lang)]
                if not languages:
                    raise ASRError(503, f"No TinyASR language packs are installed. {SETUP}")
                return {
                    "available": True,
                    "reason": None,
                    "languages": languages,
                    "default_language": "te" if "te" in languages else languages[0],
                }
        except ASRError as exc:
            return {"available": False, "reason": exc.message, "languages": [], "default_language": "te"}
        except Exception as exc:
            logger.warning("TinyASR status check failed (%s)", type(exc).__name__)
            return {
                "available": False,
                "reason": f"TinyASR is unavailable. {SETUP}",
                "languages": [],
                "default_language": "te",
            }

    def require(self, language: str) -> tuple[Path, Path]:
        if language not in LANGUAGE_PACKS:
            raise ASRError(422, f"Unsupported language. Choose one of: {', '.join(LANGUAGE_PACKS)}.")
        with self._lock:
            self._library()
        directory = model_directory()
        vad = _find_file(directory, "silero_vad.onnx")
        pack = _find_pack(directory, language)
        if vad is None:
            raise ASRError(503, f"TinyASR Silero VAD model is missing. {SETUP}")
        if pack is None:
            expected = LANGUAGE_PACKS[language][0]
            raise ASRError(
                503,
                f"The TinyASR language pack for '{language}' is missing "
                f"(models/{expected}.tzf.gz). {SETUP}",
            )
        return pack, vad

    def _release_model(self):
        if self._model and self._lib is not None:
            self._lib.tinyasr_free(self._model)
        self._model = None
        self._model_key = None

    def close(self):
        with self._lock:
            self._release_model()

    def _load(self, lib, pack: Path, vad: Path):
        key = (
            str(pack), pack.stat().st_mtime_ns,
            str(vad), vad.stat().st_mtime_ns,
        )
        if self._model and self._model_key == key:
            return self._model
        self._release_model()
        asr_data = _read_model(pack)
        vad_data = _read_model(vad)
        asr_buffer = (ctypes.c_uint8 * len(asr_data)).from_buffer_copy(asr_data)
        vad_buffer = (ctypes.c_uint8 * len(vad_data)).from_buffer_copy(vad_data)
        error = ctypes.create_string_buffer(512)
        model = lib.tinyasr_load(
            asr_buffer, len(asr_data), vad_buffer, len(vad_data), error, len(error)
        )
        if not model:
            reason = error.value.decode("utf-8", errors="replace")
            raise ASRError(503, f"Could not load TinyASR models: {reason}. {SETUP}")
        lib.tinyasr_set_threads(model, min(4, max(1, os.cpu_count() or 1)))
        self._model = model
        self._model_key = key
        return model

    def transcribe(self, data: bytes, language: str = "te", filename: str = "", content_type: str = "") -> dict:
        language = language.strip().lower()
        pack, vad = self.require(language)
        samples = decode_audio(data, filename, content_type)
        with self._lock:
            lib = self._library()
            try:
                model = self._load(lib, pack, vad)
            except ASRError:
                raise
            except (OSError, EOFError) as exc:
                raise ASRError(503, f"Could not read TinyASR models ({type(exc).__name__}). {SETUP}") from None

            error = ctypes.create_string_buffer(512)
            session = lib.tinyasr_file_new(model, language.encode("ascii"), 0, error, len(error))
            if not session:
                reason = error.value.decode("utf-8", errors="replace")
                raise ASRError(503, f"Could not start TinyASR transcription: {reason}")
            text = ""
            try:
                def drain():
                    nonlocal text
                    while True:
                        raw = lib.tinyasr_file_next(session)
                        if not raw:
                            break
                        for word in json.loads(raw.decode("utf-8")):
                            value = word.get("text", "")
                            if not value:
                                continue
                            if not text or word.get("join") or value.startswith("\n"):
                                text += value
                            else:
                                text += " " + value

                for start in range(0, len(samples), SAMPLE_RATE):
                    chunk = np.ascontiguousarray(samples[start:start + SAMPLE_RATE], dtype=np.float32)
                    pointer = chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    lib.tinyasr_file_push(session, pointer, len(chunk))
                    drain()
                lib.tinyasr_file_finish(session)
                drain()
            finally:
                lib.tinyasr_file_free(session)
        return {
            "text": text.strip(),
            "language": language,
            "duration_ms": int(round(len(samples) * 1000 / SAMPLE_RATE)),
        }


recognizer = TinyASR()
atexit.register(recognizer.close)
