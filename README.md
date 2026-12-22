# Transkriptions-Pipeline

Transkribiert alle Audio-/Video-Dateien aus `inputs/` mit [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
und legt pro Datei `.txt`, `.srt` (Untertitel) und `.json` (Segmente mit Zeitstempeln) in `outputs/` ab.

## Einrichtung

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Videodateien werden über PyAV direkt dekodiert; ein separates ffmpeg ist nicht nötig.

## Nutzung

```powershell
.\.venv\Scripts\python.exe transcribe.py --hardware      # Hardware prüfen + Modellempfehlung
.\.venv\Scripts\python.exe transcribe.py                 # alles in inputs/ transkribieren (Modell automatisch)
.\.venv\Scripts\python.exe transcribe.py --model medium --language de
.\.venv\Scripts\python.exe transcribe.py --overwrite     # bereits vorhandene Transkripte neu erzeugen
```

Dateien, für die schon ein Transkript in `outputs/` liegt, werden übersprungen.
Unterordner in `inputs/` bleiben in `outputs/` erhalten.

## Modellwahl

| Modell           | Qualität        | Geschwindigkeit auf CPU | Wann sinnvoll                              |
|------------------|-----------------|-------------------------|--------------------------------------------|
| `tiny` / `base`  | niedrig         | sehr schnell            | Tests, sehr schwache Rechner               |
| `small`          | ordentlich      | schnell                 | Standard auf Mittelklasse-CPUs             |
| `medium`         | gut             | ca. 3x langsamer als `small` | wenn Genauigkeit wichtiger ist als Zeit |
| `large-v3-turbo` | sehr gut        | ähnlich wie `medium`    | starke CPU oder GPU mit ≥ 4 GB VRAM        |
| `large-v3`       | am besten       | sehr langsam            | GPU mit ≥ 6 GB VRAM                        |

`--model auto` (Standard) wählt anhand von GPU/VRAM bzw. CPU-Threads und RAM.
Eine GPU wird nur genutzt, wenn sie CUDA 12 unterstützt (Compute Capability ≥ 5.0, also ab etwa GTX 900).
Bei Fehlern mit der GPU fällt das Skript automatisch auf die CPU zurück.
