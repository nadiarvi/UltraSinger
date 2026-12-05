"""SOME subprocess integration and note helpers."""

import json
import subprocess
from pathlib import Path
from typing import NamedTuple

from modules.console_colors import ULTRASINGER_HEAD, green_highlighted


class SomeNote(NamedTuple):
    """One note inferred by SOME, with times in seconds."""

    start: float
    end: float
    midi: float


def parse_some_json(text: str) -> list[SomeNote]:
    """Parse and chronologically sort the JSON emitted by some_runner.py."""
    payload = json.loads(text)
    notes = [
        SomeNote(float(start), float(end), float(midi))
        for start, end, midi in payload["notes"]
    ]
    return sorted(notes, key=lambda note: note.start)


def some_split_points(
    start: float,
    end: float,
    notes: list[SomeNote],
    min_note_ms: int,
) -> list[tuple[float, float]]:
    """Split an interval at SOME note starts and absorb short later pieces."""
    if end <= start:
        return [(start, end)]

    boundaries = sorted(
        {float(note.start) for note in notes if start < note.start < end}
    )
    raw_pieces = list(zip([start, *boundaries], [*boundaries, end]))
    min_note_seconds = max(0, min_note_ms) / 1000.0
    pieces: list[tuple[float, float]] = []
    for piece_start, piece_end in raw_pieces:
        if pieces and piece_end - piece_start < min_note_seconds:
            pieces[-1] = (pieces[-1][0], piece_end)
        else:
            pieces.append((piece_start, piece_end))
    return pieces


def _stderr_tail(stderr: str | None, line_count: int = 20) -> str:
    """Return a compact tail suitable for a console error."""
    if not stderr:
        return "No stderr output was produced."
    return "\n".join(stderr.strip().splitlines()[-line_count:])


def get_notes_with_some(
    audio_path: str,
    cache_folder: str,
    some_python: str,
    some_repo: str,
    some_model: str,
    skip_cache: bool = False,
) -> list[SomeNote]:
    """Run SOME in its isolated environment, or reuse its cached notes."""
    cache_path = Path(cache_folder) / "some_notes.json"
    if cache_path.is_file() and not skip_cache:
        print(
            f"{ULTRASINGER_HEAD} {green_highlighted('cache')} "
            "reusing cached SOME notes"
        )
        return parse_some_json(cache_path.read_text(encoding="utf-8"))

    required_paths = (
        ("SOME Python", Path(some_python), "file"),
        ("SOME repository", Path(some_repo), "directory"),
        ("SOME model", Path(some_model), "file"),
    )
    for label, path, expected_type in required_paths:
        exists = path.is_dir() if expected_type == "directory" else path.is_file()
        if not exists:
            raise RuntimeError(
                f"{label} {expected_type} does not exist: {path}"
            )

    runner_path = Path(__file__).with_name("some_runner.py").resolve()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        # absolute but NOT resolved: resolving a venv python follows its symlink
        # to the base interpreter and drops the venv's site-packages
        str(Path(some_python).absolute()),
        str(runner_path),
        "--some_repo",
        str(Path(some_repo).resolve()),
        "--model",
        str(Path(some_model).resolve()),
        "--wav",
        str(Path(audio_path).resolve()),
        "--out",
        str(cache_path.resolve()),
    ]
    print(f"{ULTRASINGER_HEAD} Extracting notes with SOME")
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            "SOME inference failed. Stderr tail:\n"
            f"{_stderr_tail(error.stderr)}"
        ) from error
    except OSError as error:
        raise RuntimeError(f"Could not start SOME inference: {error}") from error

    if not cache_path.is_file():
        raise RuntimeError(
            f"SOME inference completed without creating its output: {cache_path}"
        )
    return parse_some_json(cache_path.read_text(encoding="utf-8"))
