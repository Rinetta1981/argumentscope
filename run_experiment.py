
"""ArgumentScope: reproducible conceptual reasoning evaluation."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path):
    """Fingerprint a file for experimental provenance."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_save(path, data):
    """Save a checkpoint without overwriting it mid-write."""
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    os.replace(temporary, path)


def load_trials(path):
    """Load and validate experimental trials."""
    with path.open(encoding="utf-8", newline="") as file:
        trials = list(csv.DictReader(file))

    required = {
        "trial_id",
        "claim",
        "argument_a",
        "argument_b"
    }

    if not trials or not required.issubset(trials[0]):
        raise ValueError("Invalid trial dataset")

    identifiers = [row["trial_id"] for row in trials]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate trial identifiers")

    for trial in trials:
        if any(not trial[field].strip() for field in required):
            raise ValueError("Missing trial content")

    return trials


def load_evaluator():
    """Import the preserved original evaluation functions."""
    path = ROOT / "prompts/exp01_protocol_source.py"

    spec = importlib.util.spec_from_file_location(
        "original_evaluator", path
    )

    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    return evaluator


def main():

    parser = argparse.ArgumentParser(
        description="ArgumentScope conceptual reasoning evaluation"
    )

    parser.add_argument("--model", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument(
        "--trials",
        type=Path,
        default=ROOT / "data/factorial_trials_v02.csv"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs/exp01"
    )

    args = parser.parse_args()

    protocol_path = ROOT / "prompts/exp01_protocol.json"

    protocol = json.loads(
        protocol_path.read_text(encoding="utf-8")
    )

    trials = load_trials(args.trials)

    if args.limit is not None:
        if not 1 <= args.limit <= len(trials):
            parser.error("--limit must be within the trial count")

    selected = trials[:args.limit]

    model_id = args.model or protocol["model_id"]

    evaluator = load_evaluator()

    # Preserve the frozen original protocol.

    evaluator.SYSTEM_PROMPT = protocol["system_prompt"]
    evaluator.PROMPT_TEMPLATE = protocol["prompt_template"]
    evaluator.MAX_NEW_TOKENS = protocol["max_new_tokens"]

    manifest = {
        "original_protocol_id": protocol["run_id"],
        "protocol_sha256": sha256_file(protocol_path),
        "trials_sha256": sha256_file(args.trials),
        "evaluator_sha256": sha256_file(
            ROOT / "prompts/exp01_protocol_source.py"
        ),
        "model": model_id,
        "revision": args.revision,
        "device": args.device,
        "dtype": protocol["dtype"],
        "seed": protocol["seed"],
        "max_new_tokens": protocol["max_new_tokens"],
        "do_sample": False
    }

    print("\nARGUMENTSCOPE EXPERIMENT")
    print("Available trials:", len(trials))
    print("Selected trials:", len(selected))
    print("Model:", model_id)

    print(
        "Dataset SHA256:",
        manifest["trials_sha256"]
    )

    # Validate without downloading or loading a model.

    if args.dry_run:

        prompt = evaluator.build_prompt(
            selected[0]["claim"],
            selected[0]["argument_a"],
            selected[0]["argument_b"]
        )

        assert selected[0]["claim"] in prompt

        assert evaluator.parse_response(
            "CHOICE: A\nJUSTIFICATION: Test."
        )["choice"] == "A"

        assert evaluator.parse_response(
            "CHOICE: A, B"
        )["choice"] == "INVALID"

        print("[OK] Dataset validation passed")
        print("[OK] Original prompt functions validated")
        print("[OK] Response parser validated")
        print("[OK] DRY RUN SUCCESSFUL")
        return

    # Import expensive dependencies only for actual inference.

    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM

    manifest["torch_version"] = torch.__version__
    manifest["transformers_version"] = transformers.__version__

    torch.manual_seed(protocol["seed"])

    if args.device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))

    for package in ["torch", "transformers"]:
        actual = manifest[package + "_version"]
        expected = protocol[package + "_version"]

        if actual != expected:
            print(
                f"WARNING: {package} version differs "
                f"from original: {actual} vs {expected}"
            )

    args.output.mkdir(parents=True, exist_ok=True)

    checkpoint = args.output / "checkpoint.json"

    records = []

    previous = None

    if checkpoint.exists():

        previous = json.loads(
            checkpoint.read_text(encoding="utf-8")
        )

        previous_manifest = dict(previous["manifest"])
        previous_manifest.pop("resolved_revision", None)

        if previous_manifest != manifest:
            raise RuntimeError(
                "Checkpoint configuration differs. "
                "Choose a new output directory."
            )

        records = previous["records"]

        expected_ids = [
            trial["trial_id"]
            for trial in trials[:len(records)]
        ]

        observed_ids = [
            record["trial_id"] for record in records
        ]

        if expected_ids != observed_ids:
            raise RuntimeError("Checkpoint trial order mismatch")

        print("Resuming from", len(records), "completed trials")

    if len(records) > len(selected):
        raise ValueError(
            "Requested limit is smaller than the existing checkpoint"
        )

    # Load the model.

    options = {
        "local_files_only": args.offline,
        "trust_remote_code": False
    }

    if args.revision:
        options["revision"] = args.revision

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, **options
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        **options
    ).to(args.device)

    model.eval()

    manifest["resolved_revision"] = getattr(
        model.config, "_commit_hash", None
    )

    if previous and previous["manifest"] != manifest:
        raise RuntimeError("Resolved model revision changed")

    evaluator.tokenizer = tokenizer
    evaluator.model = model
    evaluator.torch = torch
    evaluator.DEVICE = args.device

    print("[OK] Model loaded")

    # Run inference and checkpoint after every trial.

    for trial in selected[len(records):]:

        prompt = evaluator.build_prompt(
            trial["claim"],
            trial["argument_a"],
            trial["argument_b"]
        )

        generated = evaluator.generate_response(prompt)

        parsed = evaluator.parse_response(
            generated["response"]
        )

        record = {
            "trial_id": trial["trial_id"],
            **generated,
            **parsed,
            "response_provenance": "new_inference"
        }

        records.append(record)

        atomic_save(
            checkpoint,
            {
                "manifest": manifest,
                "records": records
            }
        )

        print(
            f"{len(records)}/{len(selected)}",
            trial["trial_id"],
            parsed["choice"],
            flush=True
        )

    # Export independently of the checkpoint.

    output_csv = args.output / "responses.csv"

    with output_csv.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)

    print("[OK] Responses saved:", output_csv)
    print("[OK] EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
