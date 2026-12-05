"""Pitch-change segmentation helpers for vocal riffs and melismas."""

import math
from statistics import median
from typing import Optional

from modules.Pitcher.pitched_data import PitchedData
from modules.Pitcher.pitcher import VOCAL_FMAX, VOCAL_FMIN

PitchRun = tuple[float, float, Optional[int]]


def frequencies_to_fractional_midi(
    frequencies: list[float],
    confidences: list[float],
    confidence_threshold: float = 0.4,
) -> list[Optional[float]]:
    """Convert confident frequency frames to fractional MIDI values."""
    midi_values: list[Optional[float]] = []
    for frequency, confidence in zip(frequencies, confidences):
        if (
            confidence > confidence_threshold
            and frequency > 0
            and math.isfinite(frequency)
        ):
            midi_values.append(69.0 + 12.0 * math.log2(frequency / 440.0))
        else:
            midi_values.append(None)
    return midi_values


def median_filter_midi(
    midi_values: list[Optional[float]], window_size: int = 5
) -> list[Optional[float]]:
    """Median-filter voiced MIDI frames while retaining unvoiced gaps."""
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")

    radius = window_size // 2
    filtered: list[Optional[float]] = []
    for index, value in enumerate(midi_values):
        if value is None:
            filtered.append(None)
            continue

        window = midi_values[
            max(0, index - radius) : min(len(midi_values), index + radius + 1)
        ]
        voiced_values = [item for item in window if item is not None]
        filtered.append(float(median(voiced_values)))
    return filtered


def _frame_boundaries(
    frame_times: list[float], syllable_start: float, syllable_end: float
) -> list[float]:
    """Return time-cell boundaries around pitch-frame centres."""
    boundaries = [syllable_start]
    boundaries.extend(
        (left + right) / 2.0 for left, right in zip(frame_times, frame_times[1:])
    )
    boundaries.append(syllable_end)
    return boundaries


def _make_runs(notes: list[Optional[int]]) -> list[list[object]]:
    """Group consecutive equal frame notes as mutable index runs."""
    runs: list[list[object]] = []
    for index, note in enumerate(notes):
        if runs and runs[-1][2] == note:
            runs[-1][1] = index + 1
        else:
            runs.append([index, index + 1, note])
    return runs


def _coalesce_equal_runs(runs: list[list[object]]) -> list[list[object]]:
    """Join adjacent runs after one has been absorbed into another."""
    coalesced: list[list[object]] = []
    for start, end, note in runs:
        if coalesced and coalesced[-1][2] == note:
            coalesced[-1][1] = end
        else:
            coalesced.append([start, end, note])
    return coalesced


def _run_duration(run: list[object], boundaries: list[float]) -> float:
    """Measure a frame run using its surrounding time-cell boundaries."""
    return boundaries[int(run[1])] - boundaries[int(run[0])]


def _choose_neighbour(
    runs: list[list[object]], index: int, boundaries: list[float]
) -> int:
    """Choose the closest-pitch neighbour, breaking ties by duration."""
    if index == 0:
        return 1
    if index == len(runs) - 1:
        return index - 1

    previous_note = runs[index - 1][2]
    current_note = runs[index][2]
    next_note = runs[index + 1][2]

    if current_note is not None:
        previous_distance = abs(int(current_note) - int(previous_note))
        next_distance = abs(int(current_note) - int(next_note))
        if previous_distance != next_distance:
            return index - 1 if previous_distance < next_distance else index + 1

    previous_duration = _run_duration(runs[index - 1], boundaries)
    next_duration = _run_duration(runs[index + 1], boundaries)
    return index - 1 if previous_duration >= next_duration else index + 1


def _absorb_run(
    runs: list[list[object]], index: int, boundaries: list[float]
) -> list[list[object]]:
    """Relabel one run with its preferred neighbour and coalesce it."""
    neighbour = _choose_neighbour(runs, index, boundaries)
    runs[index][2] = runs[neighbour][2]
    return _coalesce_equal_runs(runs)


def _collapse_vibrato_alternations(
    runs: list[list[object]],
    boundaries: list[float],
    fractional_midi: list[Optional[float]],
    max_run_seconds: float,
) -> list[list[object]]:
    """Collapse short A-B-A semitone alternations into their mean pitch."""
    if max_run_seconds <= 0:
        return runs

    index = 0
    while index + 2 < len(runs):
        first_note = runs[index][2]
        second_note = runs[index + 1][2]
        if (
            first_note is None
            or second_note is None
            or abs(int(first_note) - int(second_note)) != 1
            or _run_duration(runs[index], boundaries) >= max_run_seconds
            or _run_duration(runs[index + 1], boundaries) >= max_run_seconds
        ):
            index += 1
            continue

        sequence_end = index + 2
        while sequence_end < len(runs):
            expected_note = (
                first_note if (sequence_end - index) % 2 == 0 else second_note
            )
            if (
                runs[sequence_end][2] != expected_note
                or _run_duration(runs[sequence_end], boundaries) >= max_run_seconds
            ):
                break
            sequence_end += 1

        if sequence_end - index < 3:
            index += 1
            continue

        frame_start = int(runs[index][0])
        frame_end = int(runs[sequence_end - 1][1])
        voiced_values = [
            value
            for value in fractional_midi[frame_start:frame_end]
            if value is not None
        ]
        mean_pitch = sum(voiced_values) / len(voiced_values)
        collapsed_note = int(math.floor(mean_pitch + 0.5))
        runs[index:sequence_end] = [[frame_start, frame_end, collapsed_note]]
        runs = _coalesce_equal_runs(runs)
        index = max(0, index - 1)

    return runs


def segment_pitch_frames(
    frame_times: list[float],
    frequencies: list[float],
    confidences: list[float],
    syllable_start: float,
    syllable_end: float,
    min_note_ms: int = 60,
    confidence_threshold: float = 0.4,
    hysteresis_semitones: float = 0.7,
    vibrato_max_run_ms: int = 150,
) -> list[PitchRun]:
    """Split one syllable into stable semitone runs from plain pitch lists."""
    if syllable_end <= syllable_start:
        return [(syllable_start, syllable_end, None)]

    syllable_duration = syllable_end - syllable_start
    min_note_seconds = max(0, min_note_ms) / 1000.0
    if syllable_duration < min_note_seconds:
        return [(syllable_start, syllable_end, None)]

    frames = sorted(
        (
            (time, frequency, confidence)
            for time, frequency, confidence in zip(
                frame_times, frequencies, confidences
            )
            if syllable_start <= time <= syllable_end
        ),
        key=lambda frame: frame[0],
    )
    if not frames:
        return [(syllable_start, syllable_end, None)]

    times = [frame[0] for frame in frames]
    midi_values = frequencies_to_fractional_midi(
        [frame[1] for frame in frames],
        [frame[2] for frame in frames],
        confidence_threshold,
    )
    if not any(value is not None for value in midi_values):
        return [(syllable_start, syllable_end, None)]

    filtered_values = median_filter_midi(midi_values, window_size=5)
    rounded_notes: list[Optional[int]] = []
    current_note: Optional[int] = None
    hysteresis = max(0.0, hysteresis_semitones)
    for value in filtered_values:
        if value is None:
            rounded_notes.append(None)
            continue
        if current_note is None or abs(value - current_note) >= hysteresis:
            current_note = int(math.floor(value + 0.5))
        rounded_notes.append(current_note)

    boundaries = _frame_boundaries(times, syllable_start, syllable_end)
    runs = _make_runs(rounded_notes)

    while len(runs) > 1:
        unvoiced_index = next(
            (index for index, run in enumerate(runs) if run[2] is None), None
        )
        if unvoiced_index is None:
            break
        runs = _absorb_run(runs, unvoiced_index, boundaries)

    while len(runs) > 1:
        short_runs = [
            (index, _run_duration(run, boundaries))
            for index, run in enumerate(runs)
            if _run_duration(run, boundaries) < min_note_seconds
        ]
        if not short_runs:
            break
        shortest_index = min(short_runs, key=lambda item: item[1])[0]
        runs = _absorb_run(runs, shortest_index, boundaries)

    runs = _collapse_vibrato_alternations(
        runs,
        boundaries,
        filtered_values,
        max(0, vibrato_max_run_ms) / 1000.0,
    )

    return [
        (boundaries[int(start)], boundaries[int(end)], note)
        for start, end, note in runs
    ]


def estimate_tuning_offset(
    frequencies: list[float],
    confidences: list[float],
    threshold: float = 0.4,
) -> float:
    """Estimate a semitone tuning offset with a circular pitch-class mean."""
    deviations = []
    for frequency, confidence in zip(frequencies, confidences):
        if not (
            confidence > threshold
            and math.isfinite(frequency)
            and VOCAL_FMIN <= frequency <= VOCAL_FMAX
        ):
            continue
        midi_value = 69.0 + 12.0 * math.log2(frequency / 440.0)
        nearest_note = math.floor(midi_value + 0.5)
        deviations.append(midi_value - nearest_note)

    if len(deviations) < 50:
        return 0.0

    mean_sine = sum(math.sin(2.0 * math.pi * value) for value in deviations)
    mean_cosine = sum(math.cos(2.0 * math.pi * value) for value in deviations)
    if math.hypot(mean_sine, mean_cosine) < 1e-12:
        return 0.0

    offset = math.atan2(mean_sine, mean_cosine) / (2.0 * math.pi)
    if offset >= 0.5:
        offset -= 1.0
    return 0.0 if abs(offset) < 1e-12 else offset


def apply_tuning_offset(pitched_data: PitchedData, offset: float) -> PitchedData:
    """Return copied pitch data shifted by the inverse tuning offset."""
    correction = 2.0 ** (-offset / 12.0)
    return PitchedData(
        list(pitched_data.times),
        [frequency * correction for frequency in pitched_data.frequencies],
        list(pitched_data.confidence),
    )


def correct_octave_errors(
    midi_notes: list[Optional[float]], word_end_flags: list[bool]
) -> list[Optional[float]]:
    """Shift isolated octave outliers toward same-word neighbouring notes."""
    corrected = list(midi_notes)
    original = list(midi_notes)
    final_index = min(len(original) - 1, len(word_end_flags))
    for index in range(1, final_index):
        neighbours_are_same_word = (
            not word_end_flags[index - 1] and not word_end_flags[index]
        )
        previous_note = original[index - 1]
        current_note = original[index]
        next_note = original[index + 1]
        if (
            previous_note is not None
            and current_note is not None
            and next_note is not None
            and neighbours_are_same_word
            and abs(previous_note - next_note) <= 2
            and abs(current_note - previous_note) >= 11
            and abs(current_note - next_note) >= 11
        ):
            neighbour_midpoint = (previous_note + next_note) / 2.0
            corrected[index] += -12 if current_note > neighbour_midpoint else 12
    return corrected
