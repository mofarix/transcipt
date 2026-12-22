"""Einfache Transkriptions-Pipeline.

Liest alle Audio-/Video-Dateien aus ``inputs/``, transkribiert sie mit
faster-whisper und schreibt die Ergebnisse (.txt, .srt, .json) nach ``outputs/``.

Beispiele:
    python transcribe.py                    # Modell automatisch nach Hardware wählen
    python transcribe.py --model medium     # Modell fest vorgeben
    python transcribe.py --language de      # Sprache vorgeben (sonst Auto-Erkennung)
    python transcribe.py --hardware         # nur Hardware-Analyse + Empfehlung anzeigen
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs"

MEDIA_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma",
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv",
}

# Grobe Richtwerte für faster-whisper (Speicherbedarf bei int8 auf CPU bzw. float16 auf GPU).
MODELS = {
    #  name               params   RAM CPU   VRAM GPU  Kommentar
    "tiny":           ("39 M",   "~1 GB",  "~1 GB",  "sehr schnell, ungenau – nur für Tests"),
    "base":           ("74 M",   "~1 GB",  "~1 GB",  "schnell, mäßige Qualität"),
    "small":          ("244 M",  "~2 GB",  "~2 GB",  "guter Kompromiss auf schwächeren CPUs"),
    "medium":         ("769 M",  "~3 GB",  "~3 GB",  "gute Qualität, auf CPU langsam"),
    "large-v3-turbo": ("809 M",  "~3 GB",  "~3 GB",  "fast large-v3-Qualität, deutlich schneller"),
    "large-v3":       ("1550 M", "~5 GB",  "~5 GB",  "beste Qualität, sehr langsam auf CPU"),
}


# --------------------------------------------------------------------------- #
# Hardware-Erkennung und Modellempfehlung
# --------------------------------------------------------------------------- #
@dataclass
class Hardware:
    cpu_threads: int
    ram_gb: float
    gpu_name: str | None = None
    vram_gb: float = 0.0
    compute_cap: float | None = None
    cuda_usable: bool = False


def _ram_gb() -> float:
    try:
        import psutil  # optional

        return psutil.virtual_memory().total / 1024**3
    except ImportError:
        pass
    if sys.platform == "win32":
        import ctypes

        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        stat = MEMSTAT()
        stat.dwLength = ctypes.sizeof(MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / 1024**3
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError, AttributeError):
        return 0.0


def _query_nvidia_smi(fields: str) -> list[str] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    return [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]


def detect_hardware() -> Hardware:
    hw = Hardware(cpu_threads=os.cpu_count() or 1, ram_gb=_ram_gb())

    info = _query_nvidia_smi("name,memory.total")
    if info:
        hw.gpu_name = info[0]
        hw.vram_gb = float(info[1]) / 1024
        cap = _query_nvidia_smi("compute_cap")  # alte Treiber kennen dieses Feld nicht
        if cap:
            try:
                hw.compute_cap = float(cap[0])
            except ValueError:
                pass

    # CTranslate2 (Backend von faster-whisper) braucht CUDA 12 -> Compute Capability >= 5.0.
    if hw.gpu_name and hw.compute_cap and hw.compute_cap >= 5.0:
        try:
            import ctranslate2

            hw.cuda_usable = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            hw.cuda_usable = False
    return hw


def recommend(hw: Hardware) -> tuple[str, str, str, str]:
    """Liefert (modell, device, compute_type, begründung)."""
    if hw.cuda_usable:
        if hw.vram_gb >= 6:
            return "large-v3", "cuda", "float16", f"GPU mit {hw.vram_gb:.0f} GB VRAM – bestes Modell"
        if hw.vram_gb >= 4:
            return "large-v3-turbo", "cuda", "float16", f"GPU mit {hw.vram_gb:.0f} GB VRAM"
        if hw.vram_gb >= 2.5:
            return "medium", "cuda", "int8_float16", f"GPU mit nur {hw.vram_gb:.1f} GB VRAM"
        return "small", "cuda", "int8_float16", f"GPU mit nur {hw.vram_gb:.1f} GB VRAM"

    # Nur CPU
    if hw.cpu_threads >= 16 and hw.ram_gb >= 16:
        model, why = "large-v3-turbo", "starke CPU"
    elif hw.cpu_threads >= 8 and hw.ram_gb >= 8:
        model, why = "small", "Mittelklasse-CPU (medium wäre genauer, aber ca. 3x langsamer)"
    elif hw.ram_gb >= 4:
        model, why = "base", "schwächere CPU"
    else:
        model, why = "tiny", "sehr wenig RAM"
    return model, "cpu", "int8", f"keine nutzbare GPU, {hw.cpu_threads} CPU-Threads, {hw.ram_gb:.0f} GB RAM – {why}"


def print_hardware_report(hw: Hardware) -> None:
    print("Hardware")
    print(f"  CPU-Threads : {hw.cpu_threads}")
    print(f"  RAM         : {hw.ram_gb:.1f} GB")
    if hw.gpu_name:
        cap = f", Compute Capability {hw.compute_cap}" if hw.compute_cap else ", Compute Capability unbekannt (alter Treiber)"
        print(f"  GPU         : {hw.gpu_name}, {hw.vram_gb:.1f} GB VRAM{cap}")
        print(f"  CUDA nutzbar: {'ja' if hw.cuda_usable else 'nein (GPU zu alt oder CUDA-Bibliotheken fehlen)'}")
    else:
        print("  GPU         : keine NVIDIA-GPU gefunden")

    model, device, ctype, why = recommend(hw)
    print("\nVerfügbare Modelle")
    for name, (params, ram, vram, note) in MODELS.items():
        mark = "->" if name == model else "  "
        print(f"  {mark} {name:<15} {params:>7}  RAM {ram:<6} {note}")
    print(f"\nEmpfehlung: {model} auf {device} ({ctype}) – {why}")


# --------------------------------------------------------------------------- #
# Ausgabeformate
# --------------------------------------------------------------------------- #
def _ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_outputs(stem: Path, segments: list[dict], meta: dict) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".txt").write_text(
        "\n".join(s["text"] for s in segments) + "\n", encoding="utf-8"
    )
    srt = [f"{i}\n{_ts(s['start'])} --> {_ts(s['end'])}\n{s['text']}\n" for i, s in enumerate(segments, 1)]
    stem.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")
    stem.with_suffix(".json").write_text(
        json.dumps({**meta, "segments": segments}, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def find_media(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS)


def load_model(name: str, device: str, compute_type: str, threads: int):
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(name, device=device, compute_type=compute_type, cpu_threads=threads), device
    except Exception as exc:  # z. B. fehlende CUDA-DLLs
        if device == "cpu":
            raise
        print(f"[!] GPU nicht nutzbar ({exc}). Weiter auf CPU.")
        return WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=threads), "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description="Media-Dateien aus inputs/ mit Whisper transkribieren.")
    ap.add_argument("--model", default="auto", help=f"auto oder eins von: {', '.join(MODELS)}")
    ap.add_argument("--language", default=None, help="Sprachcode, z. B. de oder en (Standard: Auto-Erkennung)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--input", type=Path, default=INPUT_DIR, help="Eingabeordner (Standard: inputs/)")
    ap.add_argument("--output", type=Path, default=OUTPUT_DIR, help="Ausgabeordner (Standard: outputs/)")
    ap.add_argument("--overwrite", action="store_true", help="bereits transkribierte Dateien erneut verarbeiten")
    ap.add_argument("--hardware", action="store_true", help="nur Hardware-Analyse und Empfehlung anzeigen")
    args = ap.parse_args()

    hw = detect_hardware()
    if args.hardware:
        print_hardware_report(hw)
        return 0

    rec_model, rec_device, rec_ctype, why = recommend(hw)
    model_name = rec_model if args.model == "auto" else args.model
    device = rec_device if args.device == "auto" else args.device
    compute_type = rec_ctype if device == rec_device else ("int8" if device == "cpu" else "float16")
    if args.model == "auto":
        print(f"Automatische Modellwahl: {model_name} ({why})")

    args.input.mkdir(parents=True, exist_ok=True)
    files = find_media(args.input)
    if not files:
        print(f"Keine Media-Dateien in {args.input} gefunden. Unterstützt: {', '.join(sorted(MEDIA_EXTENSIONS))}")
        return 0

    todo = []
    for f in files:
        stem = args.output / f.relative_to(args.input).with_suffix("")
        if not args.overwrite and stem.with_suffix(".txt").exists():
            print(f"[=] übersprungen (schon vorhanden): {f.name}")
            continue
        todo.append((f, stem))
    if not todo:
        print("Alles bereits transkribiert. Mit --overwrite neu erzeugen.")
        return 0

    print(f"Lade Modell '{model_name}' auf {device} ({compute_type}) ... (beim ersten Mal wird es heruntergeladen)")
    model, device = load_model(model_name, device, compute_type, threads=hw.cpu_threads)

    failed = 0
    for i, (src, stem) in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {src.name}")
        t0 = time.time()
        try:
            seg_iter, info = model.transcribe(
                str(src), language=args.language, vad_filter=True, beam_size=5
            )
            print(f"    Sprache: {info.language} ({info.language_probability:.0%}), Dauer: {info.duration / 60:.1f} min")
            segments = []
            for seg in seg_iter:
                segments.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()})
                pct = min(seg.end / info.duration, 1.0) if info.duration else 0
                print(f"\r    Fortschritt: {pct:5.1%}", end="", flush=True)
            print()
            write_outputs(stem, segments, {
                "source": str(src.relative_to(args.input)),
                "model": model_name,
                "language": info.language,
                "duration": round(info.duration, 2),
            })
            dt = time.time() - t0
            speed = info.duration / dt if dt else 0
            print(f"    fertig in {dt:.0f} s ({speed:.1f}x Echtzeit) -> {stem.with_suffix('.txt')}")
        except Exception as exc:
            failed += 1
            print(f"\n    [!] Fehler: {exc}")

    print(f"\nFertig: {len(todo) - failed} erfolgreich, {failed} fehlgeschlagen.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
