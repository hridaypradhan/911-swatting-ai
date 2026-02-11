from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel

from swat_risk.models.baseline_risk import assess_transcript

console = Console()


def read_text_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Transcript file not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace")


def transcribe_with_whisper(audio_path: Path, model_name: str) -> str:
    """
    Optional: audio -> transcript.
    Requires:
      pip install -e ".[asr]"
      FFmpeg installed on PATH
    """
    try:
        import whisper  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Whisper is not installed. Install with: pip install -e \".[asr]\""
        ) from e

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = whisper.load_model(model_name)
    result = model.transcribe(str(audio_path))
    return (result.get("text") or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline swatting-risk demo (Step 1).")
    parser.add_argument("--transcript", type=str, default=None, help="Path to transcript .txt file")
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file (optional)")
    parser.add_argument("--whisper-model", type=str, default="tiny", help="Whisper model size (tiny/base/small/...)")
    parser.add_argument("--out", type=str, default=None, help="Optional: write JSON output to this path")
    args = parser.parse_args()

    transcript_path = Path(args.transcript) if args.transcript else None
    audio_path = Path(args.audio) if args.audio else None

    if transcript_path is None and audio_path is None:
        raise SystemExit("Provide either --transcript <file.txt> or --audio <file.wav>")

    if transcript_path is not None and audio_path is not None:
        raise SystemExit("Provide only one of --transcript or --audio (not both).")

    transcript: Optional[str] = None

    if transcript_path is not None:
        transcript = read_text_file(transcript_path)
        source = f"Transcript file: {transcript_path}"
    else:
        transcript = transcribe_with_whisper(audio_path, args.whisper_model)  # type: ignore[arg-type]
        source = f"Audio file: {audio_path} (whisper={args.whisper_model})"

    assessment = assess_transcript(transcript)

    console.print(Panel.fit(source, title="Input"))
    console.print(Panel.fit(assessment.transcript_preview, title="Transcript Preview"))
    console.print(Panel.fit(json.dumps(assessment.model_dump(), indent=2), title="Risk Output (JSON)"))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(assessment.model_dump(), indent=2), encoding="utf-8")
        console.print(f"[green]Wrote output:[/green] {out_path}")


if __name__ == "__main__":
    main()
