# UltraSinger fork: pitch accuracy experiments

This is a fork of [rakuri255/UltraSinger](https://github.com/rakuri255/UltraSinger) for a
visualization course project. UltraSinger turns a song into an UltraStar karaoke file (`.txt`):
it separates the vocals, transcribes the lyrics with WhisperX, detects the BPM and assigns a
pitch to every syllable.

The upstream output had inaccurate note pitches. This fork keeps the lyrics, timing, BPM and
UltraStar writer from upstream and changes how notes and pitches are chosen:

- **Riff mode:** splits syllables at pitch changes, so runs and melismas get their own notes.
- **Tuning correction:** shifts the detected pitch to concert tuning (A = 440 Hz) before notes are assigned.
- **SOME pitcher:** an optional note extractor ([openvpi/SOME](https://github.com/openvpi/SOME)) used instead of SwiftF0.

The original upstream README is kept unchanged in [README_UPSTREAM.md](README_UPSTREAM.md).
It documents every CLI option, input mode and model.

## Branches

| Branch | Adds on top of the previous row | Use it for |
|---|---|---|
| `main` | Upstream 0.0.14.dev1, plus batch notebooks for Colab and VS Code, and `generate.sh` | Upstream behaviour with batch generation |
| `colab-batch-notebooks` | Same commit as `main` | Kept for reference only |
| `riff-pitch-segmentation` | Riff mode, tuning correction, fix for the `--quantize_to_key` flag | Songs with riffs, using SwiftF0 |
| `some-pitcher` | `--pitcher some`, output folders tagged by pitch method, Colab setup for SOME | Comparing SwiftF0 and SOME |

Each branch contains everything from the rows above it.

## Running on Google Colab (recommended)

All runs for this project are done on Colab (T4 GPU).

1. Open [`colab/UltraSinger_batch_colab.ipynb`](https://colab.research.google.com/github/nadiarvi/UltraSinger/blob/some-pitcher/colab/UltraSinger_batch_colab.ipynb)
   and choose `Runtime → Change runtime type → T4 GPU`.
2. **Setup:** installs UltraSinger from this fork. `BRANCH` selects the branch (default `some-pitcher`).
3. **Settings:** fill `SONGS` with YouTube links or uploaded file names, and set:
   - `PITCHERS`: `["swiftf0", "some"]` runs every song with both methods; use one entry to run one method.
   - `RIFF_MODE`: on by default. It applies to every song in the list.
   - `KEEP_CACHE`: keeps the separated vocals and other intermediate files in the output.
4. **SOME setup (1b):** clones SOME into its own venv and downloads the pretrained checkpoint to
   `MyDrive/ultrasinger_models/some/`, so it survives runtime resets.
5. **Generate:** runs every song once per method.
6. **4b (optional):** plays the separated vocals, to check whether backing vocals or instruments bleed through.
7. **Save:** download a zip and/or copy the output to Google Drive.

## Running locally

Install as in the upstream README ([Installation](README_UPSTREAM.md#installation)), then:

```bash
./generate.sh "input/Artist - Title.mp3"       # one or more files or YouTube URLs
./generate.sh                                  # every line of songs.txt
ULTRASINGER_ARGS="--riff_mode" ./generate.sh   # pass extra options
```

SOME needs its own Python environment (its dependencies conflict with UltraSinger's), so it is
easiest to use on Colab. To run it locally, clone SOME, install its requirements in a separate
venv, download a checkpoint from its [releases](https://github.com/openvpi/SOME/releases), and pass the paths:

```bash
cd src
python UltraSinger.py -i song.mp3 --pitcher some \
  --some_repo /path/to/SOME \
  --some_model /path/to/model_ckpt.ckpt \
  --some_python /path/to/some-venv/bin/python
```

## Options added in this fork

| Option | Default | Effect |
|---|---|---|
| `--riff_mode` | off | Splits each syllable where the pitch changes, instead of at the fixed 16th-note grid |
| `--riff_min_note_ms N` | 60 | Shortest riff note kept; shorter pieces join a neighbour |
| `--tuning_correction` / `--disable_tuning_correction` | on in riff mode, off otherwise | Shifts pitch to concert tuning before notes are assigned |
| `--quantize_to_key` / `--disable_quantize_to_key` | on, but off in riff mode | Snaps notes to the detected key |
| `--pitcher swiftf0\|some` | `swiftf0` | Chooses the source of note pitches |
| `--some_repo`, `--some_model`, `--some_python` | — | Paths to SOME, required with `--pitcher some` |
| `--skip_cache_some` | off | Runs SOME again instead of reusing `cache/some_notes.json` |

Output folders are named `Artist - Title [SwiftF0]` or `Artist - Title [SOME]`, so both versions
of a song sit side by side. File names inside the folder are unchanged.

## How the pitch methods work

- **SwiftF0 (default):** detects pitch every frame. Each syllable gets the note with the most
  confidence-weighted votes over its time span. In riff mode, syllables are split where these
  frames change pitch.
- **SOME:** a model that outputs whole notes with fractional MIDI pitch. Each syllable gets the
  SOME note it overlaps most; if none overlaps, the nearest note within 150 ms, otherwise the
  previous note. In riff mode, syllables are split where SOME notes start. SwiftF0 still runs for
  plots, key detection and the tuning offset.

## Findings so far

Compared by ear on test songs (no reference UltraStar files were available for a metric comparison):

- **SOME** matches the sung pitch more closely. It sometimes detects extra notes that are not sung,
  and the note granularity can be uneven: notes are split or merged at points that don't match the
  phrasing. Both problems show up most where the pitch changes quickly and continuously, such as
  runs, riffs and slides.
- **SwiftF0** is less accurate on pitch, but places note start and end times about as well as SOME.

## Tests

```bash
.venv/bin/python -m pytest pytest -q
```

Two tests fail on machines without the pyhyphen dictionary folder or an ffmpeg build with `libvorbis`;
they are unrelated to this fork's changes.

## License and credit

UltraSinger is by [rakuri255](https://github.com/rakuri255/UltraSinger) and contributors, MIT license.
SOME is by [openvpi](https://github.com/openvpi/SOME), MIT license.
