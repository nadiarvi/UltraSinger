"""Tests for SOME command-line settings and output naming."""

import pytest

import UltraSinger
from Settings import Settings


def test_some_cli_requires_and_records_isolated_environment(monkeypatch):
    test_settings = Settings()
    monkeypatch.setattr(UltraSinger, "settings", test_settings)

    result = UltraSinger.init_settings(
        [
            "-i",
            "song.wav",
            "--pitcher",
            "some",
            "--some_repo",
            "/some/repo",
            "--some_model",
            "/some/model.ckpt",
            "--some_python",
            "/some/venv/bin/python",
            "--skip_cache_some",
        ]
    )

    assert result.pitcher == "some"
    assert result.some_repo == "/some/repo"
    assert result.some_model == "/some/model.ckpt"
    assert result.some_python == "/some/venv/bin/python"
    assert result.skip_cache_some is True


def test_some_cli_rejects_missing_paths(monkeypatch, capsys):
    monkeypatch.setattr(UltraSinger, "settings", Settings())

    with pytest.raises(SystemExit) as error:
        UltraSinger.init_settings(["-i", "song.wav", "--pitcher", "some"])

    assert error.value.code == 1
    assert "--some_repo, --some_model, --some_python" in capsys.readouterr().out


def test_cli_rejects_unknown_pitcher(monkeypatch, capsys):
    monkeypatch.setattr(UltraSinger, "settings", Settings())

    with pytest.raises(SystemExit) as error:
        UltraSinger.init_settings(["-i", "song.wav", "--pitcher", "other"])

    assert error.value.code == 1
    assert "swiftf0|some" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("pitcher", "expected"),
    [
        ("swiftf0", "Artist - Song [SwiftF0]"),
        ("some", "Artist - Song [SOME]"),
    ],
)
def test_song_output_folder_is_tagged_by_pitch_method(pitcher, expected):
    assert UltraSinger.song_output_folder_name("Artist - Song", pitcher) == expected
