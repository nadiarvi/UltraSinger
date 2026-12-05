"""Tests for mapping SOME notes onto lyric segments."""

import librosa

import UltraSinger
from modules.Midi.midi_creator import create_midi_segments_from_some_notes
from modules.Pitcher.some_pitcher import SomeNote
from modules.Speech_Recognition.TranscribedData import TranscribedData


def _syllable(word: str, start: float, end: float) -> TranscribedData:
    return TranscribedData(word=word, start=start, end=end)


def test_largest_note_overlap_wins():
    notes = [
        SomeNote(0.0, 0.7, 60.0),
        SomeNote(0.4, 1.0, 64.0),
    ]

    segments = create_midi_segments_from_some_notes(
        [_syllable("word ", 0.2, 0.8)], notes
    )

    assert segments[0].note == "C4"


def test_note_edge_within_150_ms_is_nearest_fallback():
    notes = [SomeNote(0.5, 0.9, 62.0), SomeNote(2.0, 2.5, 67.0)]

    segments = create_midi_segments_from_some_notes(
        [_syllable("word ", 1.0, 1.2)], notes
    )

    assert segments[0].note == "D4"


def test_distant_gap_reuses_previous_segment_note():
    syllables = [
        _syllable("first", 0.0, 0.2),
        _syllable("second ", 1.0, 1.2),
    ]

    segments = create_midi_segments_from_some_notes(
        syllables, [SomeNote(0.0, 0.2, 64.0)]
    )

    assert [segment.note for segment in segments] == ["E4", "E4"]


def test_note_is_quantized_to_allowed_key():
    segments = create_midi_segments_from_some_notes(
        [_syllable("word ", 0.0, 0.5)],
        [SomeNote(0.0, 0.5, 61.0)],
        allowed_notes={"C"},
    )

    assert segments[0].note == "C4"


def test_tuning_offset_is_subtracted_before_rounding():
    segments = create_midi_segments_from_some_notes(
        [_syllable("word ", 0.0, 0.5)],
        [SomeNote(0.0, 0.5, 60.6)],
        tuning_offset=0.4,
    )

    assert segments[0].note == librosa.midi_to_note(60)


def test_some_riff_split_preserves_word_conventions_and_merges_short_piece():
    syllable = TranscribedData(
        word="riff ",
        start=0.0,
        end=0.4,
        is_hyphen=False,
        is_word_end=True,
    )
    notes = [
        SomeNote(0.0, 0.1, 60.0),
        SomeNote(0.1, 0.14, 62.0),
        SomeNote(0.14, 0.3, 64.0),
        SomeNote(0.3, 0.4, 65.0),
    ]

    segments = UltraSinger.split_syllables_by_some_notes(
        [syllable], notes, min_note_ms=60
    )

    assert [(segment.start, segment.end) for segment in segments] == [
        (0.0, 0.14),
        (0.14, 0.3),
        (0.3, 0.4),
    ]
    assert [segment.word for segment in segments] == ["riff", "~", "~ "]
    assert all(segment.is_hyphen for segment in segments)
    assert [segment.is_word_end for segment in segments] == [False, False, True]
