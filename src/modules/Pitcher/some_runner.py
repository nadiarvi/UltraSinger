"""Run SOME inference and export unrounded note pitches as JSON.

This script is intentionally independent of UltraSinger so it can be executed
with SOME's own Python environment.
"""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--some_repo", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--wav", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> None:
    """Run SOME using its own dependencies and serialize its note sequence."""
    args = parse_args()
    some_repo = Path(args.some_repo).resolve()
    model_path = Path(args.model).resolve()
    wav_path = Path(args.wav).resolve()
    output_path = Path(args.out).resolve()

    sys.path.insert(0, str(some_repo))
    os.chdir(some_repo)

    import librosa
    import torch
    import yaml

    # SOME calls torch.load without weights_only; torch>=2.6 defaults it to True,
    # which rejects Lightning checkpoints. The checkpoint is the official release.
    original_torch_load = torch.load

    def load_checkpoint(*load_args, **load_kwargs):
        load_kwargs.setdefault("weights_only", False)
        return original_torch_load(*load_args, **load_kwargs)

    torch.load = load_checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"

    import inference
    from utils.slicer2 import Slicer

    with model_path.with_name("config.yaml").open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    inference_class_path = inference.task_inference_mapping[config["task_cls"]]
    package_name, class_name = inference_class_path.rsplit(".", 1)
    inference_class = getattr(importlib.import_module(package_name), class_name)
    if not issubclass(inference_class, inference.BaseInference):
        raise TypeError(
            f"Inference class {inference_class} is not a subclass of "
            f"{inference.BaseInference}."
        )
    inference_instance = inference_class(
        config=config, model_path=model_path, device=device
    )

    waveform, _ = librosa.load(
        wav_path, sr=config["audio_sample_rate"], mono=True
    )
    chunks = Slicer(
        sr=config["audio_sample_rate"], max_sil_kept=1000
    ).slice(waveform)
    inferred_chunks = inference_instance.infer(
        [chunk["waveform"] for chunk in chunks]
    )

    notes = []
    for chunk_index, (chunk, inferred) in enumerate(
        zip(chunks, inferred_chunks)
    ):
        offset = float(chunk["offset"])
        next_offset = (
            float(chunks[chunk_index + 1]["offset"])
            if chunk_index + 1 < len(chunks)
            else None
        )
        elapsed = 0.0
        for midi, duration, is_rest in zip(
            inferred["note_midi"],
            inferred["note_dur"],
            inferred["note_rest"],
        ):
            start = offset + elapsed
            elapsed += float(duration)
            end = offset + elapsed
            if next_offset is not None:
                end = min(end, next_offset)
            if start < end and not bool(is_rest):
                notes.append([start, end, float(midi)])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump({"notes": notes}, file)


if __name__ == "__main__":
    main()
