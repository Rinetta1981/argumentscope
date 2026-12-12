# ArgumentScope v0.2

## Standalone executable research pipeline

ArgumentScope provides a configurable computational framework
for evaluating conceptual reasoning, epistemic stance sensitivity,
positional bias and counterfactual robustness in language models.

Author: Irene Theodoropoulou

## Architecture

Dataset
-> Frozen evaluation protocol
-> Model inference
-> Response parsing
-> Checkpointing
-> Statistical analysis
-> Research visualizations

## Installation

The pipeline was tested using Python 3.13 and the dependency
versions recorded in the requirements files.

For analysis without model inference:

    pip install -r requirements-analysis.txt

For the complete inference pipeline:

    pip install -r requirements.txt

Installation in a fresh external environment has not yet been
independently verified.

## Quick start: reproduce published statistics

    python analyze_results.py

No language model, API key or GPU is required.

The analysis regenerates:

- Trial-level correctness scores.
- Condition and position summaries.
- Epistemic stance sensitivity.
- Counterfactual consistency and reversal rates.
- Family-level bootstrap confidence intervals.
- Research figures.
- Analysis provenance and dataset hashes.

Outputs are saved under runs/analysis-original.

## Validate the evaluation protocol

    python run_experiment.py --dry-run

This checks the dataset, prompt construction and response parser
without loading a language model.

## Run automated tests

    python -m unittest discover -s tests -v

These tests validate the inference dry run, eleven quantitative
regression checks, five bootstrap intervals and partial-run handling.

## Execute a new experiment

Using the default model:

    python run_experiment.py

Using a local model directory:

    python run_experiment.py --model /path/to/model --offline

Using another compatible instruction-tuned model:

    python run_experiment.py --model MODEL_ID

A specific model revision can be supplied with --revision.
The default remote model identifier alone does not guarantee
the exact original Kaggle model snapshot.

## Small inference test

    python run_experiment.py --limit 2 --output runs/test

## Checkpoint resumption

First evaluate one trial:

    python run_experiment.py --limit 1 --output runs/resume-test

Then extend the same experiment:

    python run_experiment.py --limit 2 --output runs/resume-test

The existing response is preserved. The configuration must remain
consistent between both commands.

Use a separate output directory for each independent experiment.

## Analyze new model responses

    python analyze_results.py --responses runs/test/responses.csv --output runs/test-analysis --allow-partial

For a complete experiment, omit --allow-partial.

Partial experiments produce descriptive statistics only.
Full factorial metrics and bootstrap intervals require complete data.

## Validation results

- Original trial count: 96.
- Quantitative regression checks: 11/11 passed.
- Bootstrap intervals reproduced: 5/5.
- End-to-end smoke checks: 10/10 passed.
- Standalone inference smoke-test trials: 2.
- Agreement with original choices: 2/2.
- Checkpoint resumption: passed.

See metadata/pipeline_validation.json.

## Scientific integrity

The original v0.1 quantitative results are preserved separately
from all new inference runs.

The standalone pipeline has passed a two-trial end-to-end smoke
test. A complete new 96-trial execution through this pipeline
has not been performed.

The original complete model explanations were not recovered.
The ten diagnostic explanations are newly reproduced responses,
and their qualitative coding is AI-assisted and provisional.

Reference labels have not undergone independent human validation.
Generated explanations are behavioral evidence, not direct
observations of internal reasoning mechanisms.

## License

See LICENSE.
