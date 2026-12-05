"""Tests for opt-in riff pitch segmentation."""

import math

import pytest

import UltraSinger
from Settings import Settings
from modules.Midi.MidiSegment import MidiSegment
from modules.Midi.midi_creator import create_midi_segments_from_transcribed_data
from modules.Pitcher.pitch_segmentation import (
    apply_tuning_offset,
    correct_octave_errors,
    estimate_tuning_offset,
    segment_pitch_frames,
)
from modules.Pitcher.pitched_data import PitchedData
from modules.Speech_Recognition.TranscribedData import TranscribedData


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * 2 ** ((midi_note - 69) / 12)


def _pitched_data(frame_ms: int, duration_ms: int, note_at_time) -> PitchedData:
    times = [time_ms / 1000 for time_ms in range(0, duration_ms, frame_ms)]
    midi_notes = [note_at_time(time) for time in times]
    return PitchedData(
        times,
        [_midi_to_hz(note) for note in midi_notes],
        [1.0] * len(times),
    )


def test_four_note_riff_yields_four_segments_with_expected_notes():
    pitched_data = _pitched_data(
        16,
        400,
        lambda time: (
            60 if time < 0.1 else 62 if time < 0.2 else 64 if time < 0.3 else 62
        ),
    )
    syllable = TranscribedData(word="riff ", start=0.0, end=0.4)

    segments = UltraSinger.split_syllables_by_pitch_changes(
        [syllable], pitched_data, min_note_ms=60
    )
    midi_segments = create_midi_segments_from_transcribed_data(segments, pitched_data)

    assert [segment.note for segment in midi_segments] == ["C4", "D4", "E4", "D4"]
    assert [segment.word for segment in segments] == ["riff", "~", "~", "~ "]
    assert segments[-1].is_word_end is True


def test_thirty_millisecond_pitch_blip_is_absorbed():
    pitched_data = _pitched_data(
        10,
        400,
        lambda time: 62 if 0.18 <= time < 0.21 else 60,
    )

    runs = segment_pitch_frames(
        pitched_data.times,
        pitched_data.frequencies,
        pitched_data.confidence,
        0.0,
        0.4,
        min_note_ms=60,
    )

    assert runs == [(0.0, 0.4, 60)]


def test_wide_fast_vibrato_is_collapsed_to_one_run():
    pitched_data = _pitched_data(
        10,
        600,
        lambda time: 60.5 + 0.6 * math.sin(2 * math.pi * 6 * time),
    )

    runs = segment_pitch_frames(
        pitched_data.times,
        pitched_data.frequencies,
        pitched_data.confidence,
        0.0,
        0.6,
        min_note_ms=60,
    )

    assert len(runs) == 1
    assert runs[0][:2] == (0.0, 0.6)


def test_small_vibrato_stays_in_one_hysteresis_run():
    pitched_data = _pitched_data(
        10,
        600,
        lambda time: 60.0 + 0.3 * math.sin(2 * math.pi * 6 * time),
    )

    runs = segment_pitch_frames(
        pitched_data.times,
        pitched_data.frequencies,
        pitched_data.confidence,
        0.0,
        0.6,
        min_note_ms=60,
    )

    assert runs == [(0.0, 0.6, 60)]


def test_held_one_semitone_step_is_not_collapsed():
    pitched_data = _pitched_data(10, 600, lambda time: 60 if time < 0.3 else 61)

    runs = segment_pitch_frames(
        pitched_data.times,
        pitched_data.frequencies,
        pitched_data.confidence,
        0.0,
        0.6,
        min_note_ms=60,
    )

    assert [run[2] for run in runs] == [60, 61]


def test_two_hundred_millisecond_trill_is_not_collapsed():
    pitched_data = _pitched_data(
        10,
        600,
        lambda time: 60 if time < 0.2 or time >= 0.4 else 61,
    )

    runs = segment_pitch_frames(
        pitched_data.times,
        pitched_data.frequencies,
        pitched_data.confidence,
        0.0,
        0.6,
        min_note_ms=60,
    )

    assert [run[2] for run in runs] == [60, 61, 60]


def test_unvoiced_frames_do_not_create_segments():
    pitched_data = _pitched_data(16, 400, lambda _time: 60)
    pitched_data.confidence = [
        0.0 if 0.14 <= time < 0.25 else 1.0 for time in pitched_data.times
    ]

    runs = segment_pitch_frames(
        pitched_data.times,
        pitched_data.frequencies,
        pitched_data.confidence,
        0.0,
        0.4,
        min_note_ms=60,
    )

    assert runs == [(0.0, 0.4, 60)]


def test_default_path_retains_fixed_grid_split():
    assert Settings().riff_mode is False
    syllable = TranscribedData(word="riff ", start=0.0, end=0.4)

    segments = UltraSinger.split_syllables_into_segments([syllable], real_bpm=120)

    assert [segment.start for segment in segments] == [0.0, 0.125, 0.25]
    assert [segment.end for segment in segments] == [0.125, 0.25, 0.4]
    assert [segment.word for segment in segments] == ["riff", "~", "~ "]


def test_riff_mode_keeps_stepwise_tilde_notes():
    transcribed_data = [
        TranscribedData(word="riff", start=0.0, end=0.1, is_word_end=False),
        TranscribedData(word="~ ", start=0.1, end=0.2, is_hyphen=True),
    ]
    midi_segments = [
        MidiSegment("C4", 0.0, 0.1, "riff"),
        MidiSegment("D4", 0.1, 0.2, "~ "),
    ]

    merged_midi, merged_text = UltraSinger.merge_syllable_segments(
        midi_segments, transcribed_data, real_bpm=120, riff_mode=True
    )

    assert [segment.note for segment in merged_midi] == ["C4", "D4"]
    assert len(merged_text) == 2


def test_octave_cleanup_only_changes_isolated_same_word_outlier():
    assert correct_octave_errors([60, 72, 61, 74], [False, False, True, True]) == [
        60,
        60,
        61,
        74,
    ]


def test_positive_tuning_offset_is_estimated_and_applied():
    midi_notes = [60.35] * 20 + [64.35] * 20 + [67.35] * 20
    pitched_data = PitchedData(
        [index * 0.01 for index in range(len(midi_notes))],
        [_midi_to_hz(note) for note in midi_notes],
        [1.0] * len(midi_notes),
    )

    offset = estimate_tuning_offset(pitched_data.frequencies, pitched_data.confidence)
    corrected = apply_tuning_offset(pitched_data, offset)
    corrected_notes = [
        round(69 + 12 * math.log2(frequency / 440.0))
        for frequency in corrected.frequencies
    ]

    assert offset == pytest.approx(0.35, abs=0.02)
    assert corrected is not pitched_data
    assert corrected_notes == [60] * 20 + [64] * 20 + [67] * 20


def test_negative_tuning_offset_is_estimated():
    frequencies = [_midi_to_hz(note - 0.45) for note in ([60, 64, 67] * 20)]

    offset = estimate_tuning_offset(frequencies, [1.0] * len(frequencies))

    assert offset == pytest.approx(-0.45, abs=0.02)


def test_tuning_estimate_wraps_noise_across_half_semitone_boundary():
    midi_notes = [60.48] * 31 + [60.52] * 29

    offset = estimate_tuning_offset(
        [_midi_to_hz(note) for note in midi_notes],
        [1.0] * len(midi_notes),
    )

    assert 0.45 < offset < 0.5


def test_tuning_estimate_requires_fifty_confident_frames():
    frequencies = [_midi_to_hz(60.35)] * 49

    assert estimate_tuning_offset(frequencies, [1.0] * 49) == 0.0


@pytest.mark.parametrize(
    ("flag", "expected", "explicit"),
    [
        ("--quantize_to_key", True, True),
        ("--disable_quantize_to_key", False, False),
    ],
)
def test_quantization_flags_are_boolean(flag, expected, explicit, monkeypatch):
    test_settings = Settings()
    monkeypatch.setattr(UltraSinger, "settings", test_settings)

    UltraSinger.init_settings(["-i", "song.wav", flag])

    assert test_settings.quantize_to_key is expected
    assert test_settings.quantize_to_key_explicit is explicit


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        ("--tuning_correction", True),
        ("--disable_tuning_correction", False),
    ],
)
def test_tuning_correction_flags_are_boolean(flag, expected, monkeypatch):
    test_settings = Settings()
    monkeypatch.setattr(UltraSinger, "settings", test_settings)

    UltraSinger.init_settings(["-i", "song.wav", flag])

    assert test_settings.tuning_correction is expected


@pytest.mark.parametrize(
    ("riff_mode", "explicit_setting", "enabled"),
    [
        (False, None, False),
        (True, None, True),
        (True, False, False),
        (False, True, True),
    ],
)
def test_tuning_correction_default_depends_on_riff_mode(
    riff_mode, explicit_setting, enabled, monkeypatch
):
    test_settings = Settings(riff_mode=riff_mode, tuning_correction=explicit_setting)
    monkeypatch.setattr(UltraSinger, "settings", test_settings)
    pitched_data = _pitched_data(10, 600, lambda _time: 60.35)

    corrected = UltraSinger.correct_tuning_if_enabled(pitched_data)

    assert (corrected is not pitched_data) is enabled
