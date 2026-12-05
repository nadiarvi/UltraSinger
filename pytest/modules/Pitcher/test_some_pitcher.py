"""Tests for the isolated SOME subprocess wrapper."""

import json
from pathlib import Path
from unittest.mock import Mock

from modules.Pitcher.some_pitcher import (
    SomeNote,
    get_notes_with_some,
    parse_some_json,
)


def test_parse_some_json_sorts_notes_by_start():
    notes = parse_some_json(
        json.dumps({"notes": [[1.0, 1.5, 64.25], [0.1, 0.4, 60.5]]})
    )

    assert notes == [SomeNote(0.1, 0.4, 60.5), SomeNote(1.0, 1.5, 64.25)]


def test_get_notes_with_some_reuses_runner_output_from_cache(tmp_path, monkeypatch):
    some_python = tmp_path / "some-python"
    some_repo = tmp_path / "some-repo"
    some_model = tmp_path / "model.ckpt"
    audio_path = tmp_path / "audio.wav"
    cache_folder = tmp_path / "cache"
    some_python.touch()
    some_repo.mkdir()
    some_model.touch()
    audio_path.touch()

    run_mock = Mock()

    def write_runner_output(command, **kwargs):
        output_path = Path(command[command.index("--out") + 1])
        output_path.write_text(
            json.dumps({"notes": [[0.2, 0.5, 62.75]]}),
            encoding="utf-8",
        )

    run_mock.side_effect = write_runner_output
    monkeypatch.setattr("modules.Pitcher.some_pitcher.subprocess.run", run_mock)

    first = get_notes_with_some(
        str(audio_path),
        str(cache_folder),
        str(some_python),
        str(some_repo),
        str(some_model),
    )
    second = get_notes_with_some(
        str(audio_path),
        str(cache_folder),
        str(some_python),
        str(some_repo),
        str(some_model),
    )

    assert first == second == [SomeNote(0.2, 0.5, 62.75)]
    run_mock.assert_called_once()
    assert run_mock.call_args.kwargs == {
        "check": True,
        "capture_output": True,
        "text": True,
    }
