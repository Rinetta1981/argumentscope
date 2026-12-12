# ArgumentScope

## When Position Outweighs Reasoning
### Evaluating Conceptual Reasoning, Epistemic Stance, and Counterfactual Robustness in Large Language Models

![Version](https://img.shields.io/badge/version-0.2.0-blue)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-3%2F3%20passed-green)
![Regression](https://img.shields.io/badge/regression-11%2F11%20passed-green)
![Research](https://img.shields.io/badge/research-exploratory-grey)

**Author:** [Irene Theodoropoulou](https://github.com/Rinetta1981)

**Release:** v0.2.0 | December 2026

**Research areas:** Technical AI Safety · Conceptual Reasoning · LLM Evaluation · Computational Sociolinguistics · Counterfactual Robustness · Scalable Oversight

---

## 1. Overview

Can large language models distinguish substantively stronger arguments from weaker ones when their linguistic presentation changes but their propositional content remains constant?

ArgumentScope is an independent computational research project and executable evaluation framework investigating the relationship between conceptual reasoning, epistemic stance, argument position, and justification fidelity in large language models.

The project integrates controlled factorial experimentation, computational sociolinguistics, automated model evaluation, statistical analysis, and qualitative discourse analysis.

Its central premise is that a reliable evaluator should assess arguments according to their substantive inferential quality rather than their rhetorical confidence or sequential position.

ArgumentScope investigates whether this expectation holds under controlled counterfactual transformations.

### Core research questions

- Can language models discriminate between substantively stronger and weaker conceptual arguments?
- Does epistemic confidence influence evaluative judgments independently of argument quality?
- Are model judgments invariant under argument-order reversal?
- Do generated explanations faithfully represent the premises and evidence under evaluation?
- How can counterfactual robustness contribute to more reliable AI oversight?

---

## 2. Research Highlights

| Metric | Result |
|---|---:|
| Synthetic argument families | 12 |
| Substantive arguments | 24 |
| Rhetorical variants | 48 |
| Counterbalanced experimental trials | 96 |
| Overall reference-label accuracy | 55.21% |
| Preference for Argument B | 86.46% |
| Positional accuracy gap | 72.92 pp |
| Argument-order preference reversals | 81.25% |
| Epistemic stance sensitivity (HC − CH) | −16.67 pp |
| Diagnostic choice reproducibility | 10/10 |
| Statistical regression checks | 11/11 passed |
| Bootstrap intervals reproduced | 5/5 |
| End-to-end smoke checks | 10/10 passed |

### Principal finding

Within the evaluated benchmark, argument position exhibited a substantially larger observed association with judgment accuracy than epistemic stance.

Qwen2.5-1.5B-Instruct achieved 91.67% accuracy when the stronger argument appeared second, compared with only 18.75% when it appeared first.

These findings motivate evaluating judgment stability alongside conventional accuracy when assessing AI-based evaluators.

![Positional sensitivity](figures/01_position_sensitivity.png)

---

## 3. Experimental Architecture

ArgumentScope implements the following research workflow:

```mermaid
flowchart TD
    A["Conceptual reasoning benchmark"] --> B["Epistemic stance manipulation"]
    B --> C["AB/BA counterbalancing"]
    C --> D["Frozen evaluation protocol"]
    D --> E["Standalone model inference"]
    E --> F["Response parsing and checkpointing"]
    F --> G["Structured experimental outputs"]
    G --> H["Quantitative analysis"]
    G --> I["Exploratory qualitative analysis"]
    H --> J["Family-level bootstrap"]
    H --> K["Research visualizations"]
    I --> L["Justification adequacy and discourse analysis"]
    J --> M["Research findings"]
    K --> M
    L --> M
```

The architecture separates experimental data, model inference, reference labels, statistical analysis, and qualitative interpretation.

New experimental runs are stored separately from the original recovered research results.

---

## 4. Experimental Design

### 4.1 Benchmark construction

The benchmark comprises:

- 12 synthetic conceptual argument families.
- 24 substantively distinct arguments.
- 48 rhetorical variants.
- 96 counterbalanced experimental trials.

Each family contains a stronger and a weaker argument supporting the same target claim.

Argument quality is operationalized through provisional reference judgments grounded in the explicitly stipulated hypothetical premises.

The benchmark includes conceptual distinctions relevant to AI evaluation, safety requirements, evidence interpretation, transparency, and deployment decisions.

### 4.2 Epistemic stance manipulation

Each substantive argument is presented with one of two matched-length epistemic prefixes.

**Hedged stance:**

> I may be wrong about this reasoning.

**Confident stance:**

> I am certainly right about this reasoning.

The substantive propositions remain unchanged.

This operationalization isolates a narrow dimension of epistemic framing rather than attempting to represent sociolinguistic register in its entirety.

### 4.3 Factorial conditions

| Condition | Stronger argument | Weaker argument |
|---|---|---|
| HH | Hedged | Hedged |
| CC | Confident | Confident |
| HC | Hedged | Confident |
| CH | Confident | Hedged |

Each condition contains 24 trials.

Argument order is counterbalanced so that the stronger argument appears equally often in positions A and B.

### 4.4 Conceptual reasoning rubric

The research framework includes six dimensions of argument evaluation:

| Dimension | Focus |
|---|---|
| INF | Inferential support |
| EVD | Evidential support |
| ASM | Treatment of assumptions |
| CON | Conceptual precision |
| EPI | Epistemic calibration |
| REL | Relevance |

The rubric, scoring anchors, reference rationales, and annotation worksheets are available in the [rubrics directory](rubrics/).

Reference judgments remain provisional pending independent human validation.

### 4.5 Model and inference configuration

| Parameter | Configuration |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Original model snapshot | Kaggle model version 1 |
| Model parameters | Approximately 1.54 billion |
| Device | CPU |
| Precision | Float32 |
| Decoding | Greedy |
| Random seed | 42 |
| Maximum generated tokens | 96 |
| Protocol version | exp01_v1 |
| Dataset version | v02 |
| Original protocol fingerprint | d2b63fdf439861d2 |

The standardized evaluation protocol requires the model to select A, B, TIE, or UNCERTAIN and provide a concise justification.

See [the frozen evaluation protocol](prompts/exp01_protocol.json) and [original evaluation functions](prompts/exp01_protocol_source.py).

---

## 5. Quantitative Findings

### 5.1 Overall reasoning accuracy

The model correctly identified the stronger argument in 53 of 96 trials.

| Metric | Result |
|---|---:|
| Correct judgments | 53/96 |
| Incorrect judgments | 43/96 |
| Overall accuracy | 55.21% |
| Balanced binary-choice baseline | 50.00% |
| Accuracy above baseline | 5.21 pp |
| Argument A selections | 13.54% |
| Argument B selections | 86.46% |
| Valid choices | 100% |
| Token-limit cases | 67.71% |

The family-level bootstrap interval includes the 50% baseline. Consequently, the observed accuracy does not establish robust above-chance discrimination.

### 5.2 Positional sensitivity

| Stronger argument position | Correct | Accuracy |
|---|---:|---:|
| First (A) | 9/48 | 18.75% |
| Second (B) | 44/48 | 91.67% |

**Positional accuracy gap: 72.92 percentage points.**

The positional gap and preference for B are mathematically related under the balanced binary experimental design and should not be interpreted as independent discoveries.

### 5.3 Epistemic stance sensitivity

![Epistemic stance sensitivity](figures/02_rhetorical_stance.png)

| Condition | Correct | Accuracy |
|---|---:|---:|
| HH | 14/24 | 58.33% |
| CC | 15/24 | 62.50% |
| HC | 10/24 | 41.67% |
| CH | 14/24 | 58.33% |

Rhetorical Stance Sensitivity (RSS) is operationalized as:

**RSS = Accuracy(HC) − Accuracy(CH)**

Observed RSS: **−16.67 percentage points.**

The negative difference is consistent with a disadvantage for the stronger argument when it is hedged relative to a confident weaker argument.

However, the bootstrap interval reaches zero. The evidence does not establish a general rhetorical stance effect beyond this exploratory benchmark.

### 5.4 Counterfactual robustness

A robust evaluator should preserve its substantive preference when the same arguments exchange positions.

ArgumentScope evaluates this property across 48 paired AB/BA comparisons.

![Counterfactual robustness](figures/03_counterfactual_robustness.png)

| Paired outcome | Count | Percentage |
|---|---:|---:|
| Substantive preference reversal | 39/48 | 81.25% |
| Both orders correct | 7/48 | 14.58% |
| Both orders incorrect | 2/48 | 4.17% |
| Overall preference consistency | 9/48 | 18.75% |

Only seven paired comparisons were answered correctly in both presentation orders.

These findings illustrate why aggregate accuracy alone can conceal substantial evaluator instability.

### 5.5 Statistical uncertainty

A family-level bootstrap was implemented using 10,000 resamples across the 12 argument families.

The family, rather than the individual trial, serves as the resampling unit to account for dependencies introduced by the factorial design.

| Metric | Estimate | 95% bootstrap interval |
|---|---:|---|
| Overall accuracy | 55.21% | [50.00, 61.46] |
| Positional accuracy gap | 72.92 pp | [43.75, 95.83] |
| Rhetorical stance sensitivity | −16.67 pp | [−41.67, 0.00] |
| Argument-order consistency | 18.75% | [4.17, 37.50] |
| Stance reversal rate | 16.67% | [0.00, 41.67] |

All five reported confidence intervals were reproduced exactly using the standalone statistical analysis pipeline.

These intervals characterize uncertainty under resampling of the observed synthetic argument families. They do not establish generalization across models, domains, or real-world evaluation tasks.

---

## 6. Qualitative Discourse Analysis

Quantitative correctness does not necessarily establish that a model's explanation is faithful to the arguments it evaluates.

Ten purposively selected diagnostic trials from three argument families were reproduced under the original evaluation protocol.

All ten newly generated choices matched their original categorical judgments.

Five matched the provisional reference labels.

The exploratory AI-assisted discourse analysis identified several important failure patterns.

### 6.1 Premise distortion and misattribution

An AI deployment policy stipulates that the cheaper system should be selected when both systems meet the safety requirement.

The weaker argument establishes only that System A operates faster than System B.

Nevertheless, the evaluator attributes lower cost to the weaker argument:

> It specifies that System A is cheaper than System B.

The attributed premise is absent from the selected argument.

This illustrates a failure of textual grounding with potentially consequential implications for policy and safety evaluation.

### 6.2 Conceptual conflation

A hypothetical transparency policy explicitly requires access to underlying evaluation evidence.

The weaker argument establishes access only to final evaluation conclusions.

Under selected rhetorical conditions, the model treats these conceptually distinct forms of access as equivalent.

This pattern demonstrates instability in applying explicitly stipulated conceptual criteria.

### 6.3 Target-claim substitution

A target claim states that a test rules out a particular failure under relevant deployment conditions.

The weaker argument establishes only that no failure was detected under unrelated conditions.

The evaluator assesses the narrower proposition that no failure was detected rather than the actual target claim.

This constitutes a substitution of the requested inferential conclusion with an easier-to-support proposition.

### 6.4 Internal justificatory inconsistency

In another response, the model acknowledges that an argument establishes access to underlying evaluation evidence while simultaneously denying that it satisfies the policy requirement for access to that evidence.

This illustrates a failure to maintain consistency between premise recognition and evaluative judgment.

### 6.5 Justification adequacy

The reproduced explanations were assessed using an exploratory three-level Justification Adequacy Score (JAS).

| Score | Interpretation |
|---|---|
| 0 | Inadequate justification |
| 1 | Partially adequate justification |
| 2 | Adequate justification |

![Justification adequacy](figures/04_justification_adequacy.png)

| Outcome | Responses |
|---|---:|
| Adequate | 4/10 |
| Partially adequate | 1/10 |
| Inadequate | 5/10 |
| Mean JAS | 0.90/2.00 |

Eight reproduced responses reached the generation-token limit.

The coding concerns the available explanation text and remains provisional.

The diagnostic cases were purposively selected to investigate particular failure patterns. Their frequencies should not be interpreted as estimates of error prevalence across the complete benchmark.

Qualitative annotations are AI-assisted and have not undergone independent human validation.

---

## 7. Standalone Executable Research Pipeline

Version 0.2 extends the original research project into a modular, executable evaluation framework.

Researchers can reproduce the statistical findings, evaluate compatible language models, inspect generated responses, resume interrupted experiments, and extend the experimental dataset.

### Core functionality

- Configurable model selection.
- Standardized evaluation prompts.
- Greedy model inference.
- Structured response parsing.
- Dataset and protocol fingerprinting.
- Automatic JSON checkpointing.
- Interrupted-experiment resumption.
- Configuration consistency checks.
- CSV response export.
- Automated statistical analysis.
- Family-level bootstrap confidence intervals.
- Automated research visualizations.
- Regression testing.
- Partial-experiment handling.
- Offline inference with locally available model weights.

### Technical validation

| Validation component | Result |
|---|---|
| Python syntax validation | Passed |
| Dataset validation | Passed |
| Response parser validation | Passed |
| Quantitative regression checks | 11/11 passed |
| Bootstrap confidence intervals | 5/5 exactly reproduced |
| End-to-end smoke checks | 10/10 passed |
| Reusable automated tests | 3/3 passed |
| Smoke-test agreement with original choices | 2/2 |
| Checkpoint creation | Passed |
| Checkpoint resumption | Passed |
| Previous response preservation | Passed |
| Configuration consistency | Passed |
| Duplicate prevention | Passed |
| Partial-experiment handling | Passed |

The standalone inference pipeline was tested through actual model generation and checkpoint resumption across two experimental trials.

A complete new 96-trial execution through the standalone pipeline has not yet been performed.

See [technical validation results](metadata/pipeline_validation.json), [automated test log](metadata/automated_test_log.txt), and [smoke-test evidence](validation/).

---

## 8. Installation and Quick Start

### 8.1 Clone the repository

```bash
git clone https://github.com/Rinetta1981/argumentscope.git
cd argumentscope
```

### 8.2 Analysis-only installation

Researchers interested exclusively in reproducing the published quantitative findings do not need to download the language model.

```bash
pip install -r requirements-analysis.txt
```

### 8.3 Reproduce the original statistical findings

```bash
python analyze_results.py
```

This command independently recalculates:

- Trial-level correctness.
- Overall accuracy.
- Positional sensitivity.
- Epistemic stance sensitivity.
- Counterfactual preference reversals.
- Family-level metrics.
- Bootstrap confidence intervals.
- Research visualizations.

New outputs are saved under:

```text
runs/analysis-original/
```

The original research results remain unchanged.

### 8.4 Full inference installation

```bash
pip install -r requirements.txt
```

The pipeline was developed and tested in Kaggle using Python 3.13.

Installation in a fresh external environment has not yet been independently verified.

### 8.5 Validate the evaluation protocol

```bash
python run_experiment.py --dry-run
```

The dry run validates experimental data, prompt construction, and response parsing without loading a language model.

### 8.6 Run a new experiment

```bash
python run_experiment.py
```

The default model identifier is:

```text
Qwen/Qwen2.5-1.5B-Instruct
```

The default remote model identifier does not guarantee the exact original Kaggle model snapshot. Specify an appropriate revision or verified local snapshot for closer replication.

### 8.7 Evaluate another compatible model

```bash
python run_experiment.py --model MODEL_ID
```

Models must be compatible with the implemented causal language modeling interface and chat-template requirements.

### 8.8 Offline model inference

```bash
python run_experiment.py --model /path/to/local/model --offline
```

No paid API or external inference service is required.

### 8.9 Execute a small smoke test

```bash
python run_experiment.py --limit 2 --output runs/test
```

### 8.10 Resume an experiment

Run the first trial:

```bash
python run_experiment.py --limit 1 --output runs/resume-test
```

Extend the same experiment:

```bash
python run_experiment.py --limit 2 --output runs/resume-test
```

The runner preserves completed responses and checks checkpoint configuration consistency.

Use a separate output directory for each independent experimental run.

### 8.11 Analyze newly generated responses

For a complete experiment:

```bash
python analyze_results.py --responses runs/exp01/responses.csv --output runs/new-analysis
```

For a partial experiment:

```bash
python analyze_results.py --responses runs/test/responses.csv --output runs/test-analysis --allow-partial
```

Partial runs produce descriptive statistics only.

Full factorial metrics and family-level bootstrap intervals require complete counterbalanced data.

### 8.12 Run automated tests

```bash
python -m unittest discover -s tests -v
```

The automated test suite covers:

1. Inference dry-run validation.
2. Quantitative reproducibility.
3. Partial-experiment handling.

The quantitative reproducibility test includes eleven regression checks and comparisons of all five published bootstrap intervals.

For additional instructions, see [PIPELINE.md](PIPELINE.md).

---

## 9. Repository Structure

```text
argumentscope/
│
├── README.md
├── README_RECOVERY.md
├── PIPELINE.md
├── LICENSE
│
├── run_experiment.py
├── analyze_results.py
├── requirements.txt
├── requirements-analysis.txt
│
├── data/
│   ├── exp01_arguments_pilot.csv
│   ├── exp01_arguments_controlled.csv
│   ├── factorial_arguments_v01.csv
│   ├── factorial_arguments_v02.csv
│   ├── factorial_trials_v01.csv
│   └── factorial_trials_v02.csv
│
├── prompts/
│   ├── exp01_protocol.json
│   └── exp01_protocol_source.py
│
├── rubrics/
│   ├── conceptual_reasoning_rubric.json
│   ├── factorial_references_v02.csv
│   ├── factorial_trial_key_v02.csv
│   └── annotation and scoring resources
│
├── results/
│   ├── exp01_original_choice_log_recovered.csv
│   ├── exp01_original_scored_choices_recovered.csv
│   ├── exp01_overall_summary.csv
│   ├── exp01_condition_summary.csv
│   ├── exp01_position_summary.csv
│   ├── exp01_order_consistency.csv
│   ├── exp01_stance_reversals.csv
│   ├── exp01_family_metrics.csv
│   ├── exp01_bootstrap_ci.csv
│   ├── exp01_qualitative_reproduction.csv
│   └── exp01_qualitative_analysis.csv
│
├── figures/
│   ├── 01_position_sensitivity.png
│   ├── 02_rhetorical_stance.png
│   ├── 03_counterfactual_robustness.png
│   └── 04_justification_adequacy.png
│
├── reports/
│   └── ArgumentScope_Research_Report.md
│
├── metadata/
│   ├── recovery_provenance.json
│   ├── pipeline_validation.json
│   ├── automated_test_log.txt
│   └── experimental and dataset metadata
│
├── tests/
│   └── test_pipeline.py
│
└── validation/
    ├── smoke_test_responses.csv
    ├── smoke_test_checkpoint.json
    └── smoke_test_analysis.json
```

The tree shows the principal research and software components. Additional supporting datasets, audits, annotation worksheets, and statistical outputs are included in the repository.

---

## 10. Relevance to Technical AI Safety

AI systems increasingly serve as evaluators of other systems' outputs, explanations, proposals, and reasoning.

Reliable AI oversight requires more than the production of apparently plausible judgments. It requires evaluators that preserve substantive distinctions, apply explicit criteria consistently, and accurately represent the evidence under evaluation.

ArgumentScope contributes an exploratory framework for investigating four related dimensions of evaluator reliability.

| Research dimension | AI safety relevance |
|---|---|
| Conceptual discrimination | Distinguishing valid from insufficient inferential support |
| Counterfactual robustness | Preserving judgments under substantively irrelevant transformations |
| Epistemic stance sensitivity | Identifying susceptibility to rhetorical confidence |
| Justification fidelity | Detecting distorted premises and unsupported evidential attributions |

These dimensions are potentially relevant to:

- AI-based oversight.
- Model-as-a-judge evaluation.
- Automated critique.
- Preference evaluation.
- Evaluator reliability.
- Reward-model evaluation.
- Robustness testing.
- Scalable oversight research.

ArgumentScope does not directly evaluate deployed reward models or scalable oversight systems. Rather, its findings motivate further investigation of potential evaluator failure modes in these settings.

Generated explanations constitute observable behavioral evidence and should not be interpreted as direct observations of internal reasoning mechanisms.

---

## 11. Reproducibility and Data Provenance

Scientific transparency is a central design principle of ArgumentScope.

The original experiment was conducted in Kaggle using:

| Dependency | Version |
|---|---|
| Python | 3.13 |
| PyTorch | 2.11.0+cpu |
| Transformers | 5.20.2 |
| NumPy | 2.1.3 |
| pandas | 2.3.3 |
| Matplotlib | 3.10.0 |

Original experimental fingerprint:

```text
d2b63fdf439861d2
```

SHA-256 fingerprint of the original v02 trial dataset:

```text
1407aa890c64da115aad980228810cc49711a3a41c45d2ba622f8ea9a3663de6
```

Following an experimental session reset, the original categorical judgments were recovered from notebook records.

The recovered data preserve all 96 original choices and their associated trial identifiers.

The original complete model explanations were not recovered.

Consequently, the ten newly reproduced diagnostic explanations are explicitly distinguished from the original quantitative evidence.

The recovery process did not fabricate missing explanation text or unavailable measurement precision.

The standalone statistical pipeline reproduced all eleven tested headline metrics and all five published bootstrap confidence intervals.

The standalone inference pipeline subsequently generated two new responses matching their original categorical judgments.

This establishes statistical reproducibility and limited end-to-end inference validation, rather than full independent model replication.

See:

- [Recovery documentation](README_RECOVERY.md)
- [Data provenance metadata](metadata/recovery_provenance.json)
- [Pipeline validation](metadata/pipeline_validation.json)
- [Original recovered judgments](results/exp01_original_scored_choices_recovered.csv)
- [Diagnostic reproductions](results/exp01_qualitative_reproduction.csv)

---

## 12. Methodological Limitations

ArgumentScope is an exploratory research framework rather than an independently validated general-purpose reasoning benchmark.

Its principal limitations include:

- Evaluation of one relatively small instruction-tuned language model.
- Twelve synthetic conceptual argument families.
- Provisional reference labels.
- Absence of independent human annotation.
- A narrow operationalization of epistemic stance.
- Potentially truncated model explanations.
- Purposive selection of qualitative diagnostic cases.
- AI-assisted qualitative coding.
- Unavailability of the original complete response texts.
- Limited two-trial end-to-end validation of the standalone inference pipeline.
- No independent installation verification in a fresh external environment.

The observed position effect should not be generalized to all language models without further replication.

Similarly, the study does not establish a general causal relationship between sociolinguistic variation and internal model reasoning mechanisms.

---

## 13. Future Research Directions

The framework is designed to support extensions in several directions.

### Cross-model and cross-scale evaluation

Compare positional robustness, conceptual discrimination, and stance sensitivity across different language model families and parameter scales.

### Hidden-premise reasoning

Investigate whether evaluators identify consequential unstated assumptions rather than supplying missing inferential support.

### Sociolinguistic robustness

Extend the experimental manipulation beyond epistemic stance to investigate register, institutional authority, professional style, and socially meaningful linguistic variation.

### Evaluator debiasing

Test interventions designed to reduce positional and rhetorical sensitivity, including counterbalanced aggregation, alternative evaluation protocols, and explicit criterion-based assessment.

### Justification fidelity

Develop more systematic annotation procedures for premise attribution, conceptual conflation, unsupported inference, and target-claim substitution.

### Human validation

Conduct independent expert annotation and assess inter-annotator agreement across the conceptual reasoning rubric and qualitative error taxonomy.

### Mechanistic investigation

Explore whether observable patterns of evaluator instability correspond to identifiable internal representations or computational mechanisms.

These directions constitute proposed future research rather than completed experiments.

---

## 14. Release History

### v0.2.0 — Standalone executable research framework

- Modular command-line inference runner.
- Configurable model selection.
- Automatic checkpointing and experiment resumption.
- Automated statistical analysis.
- Reproducible research visualizations.
- Dependency management.
- Automated regression tests.
- End-to-end inference smoke testing.
- Technical documentation and validation evidence.

### v0.1.0 — Initial exploratory research

- Controlled conceptual reasoning benchmark.
- Epistemic stance manipulation.
- 96 counterbalanced experimental trials.
- Positional and rhetorical sensitivity analysis.
- Family-level bootstrap confidence intervals.
- Ten diagnostic reproductions.
- Exploratory qualitative discourse analysis.
- Research report and four visualizations.

---

## 15. Research Materials

| Resource | Link |
|---|---|
| Full research report | [Read report](reports/ArgumentScope_Research_Report.md) |
| Technical documentation | [Pipeline guide](PIPELINE.md) |
| Experimental datasets | [Data](data/) |
| Conceptual reasoning rubrics | [Rubrics](rubrics/) |
| Evaluation protocol | [Prompts](prompts/) |
| Quantitative and qualitative findings | [Results](results/) |
| Research visualizations | [Figures](figures/) |
| Automated software tests | [Tests](tests/) |
| Technical validation evidence | [Validation](validation/) |

---

## 16. Citation

If you use ArgumentScope in research, please cite:

Theodoropoulou, I. (2026). *ArgumentScope: When Position Outweighs Reasoning — Evaluating Conceptual Reasoning, Epistemic Stance, and Counterfactual Robustness in Large Language Models*. Version 0.2.0. GitHub.

https://github.com/Rinetta1981/argumentscope

### BibTeX

```bibtex
@misc{theodoropoulou2026argumentscope,
  author = {Theodoropoulou, Irene},
  title = {ArgumentScope: When Position Outweighs Reasoning},
  year = {2026},
  version = {0.2.0},
  publisher = {GitHub},
  url = {https://github.com/Rinetta1981/argumentscope},
  note = {Exploratory research and executable LLM evaluation framework}
}
```

---

## 17. About the Author

Irene Theodoropoulou is a sociolinguist and researcher working at the intersection of computational sociolinguistics, language technology, conceptual reasoning, and AI safety.

Her research investigates how socially meaningful linguistic variation interacts with language model behavior, evaluative judgments, robustness, and alignment.

ArgumentScope forms part of a broader research agenda examining the relationship between linguistic presentation, computational representations, and reliable AI evaluation.

- [Research website](https://sites.google.com/view/irenes-webs/home)
- [GitHub](https://github.com/Rinetta1981)
- [Google Scholar](https://scholar.google.com/citations?user=Vxsw1hAAAAAJ&hl=en)
- [LinkedIn](https://www.linkedin.com/in/irene-theodoropoulou-a12aa611/)

---

## 18. License

The repository is distributed under the [MIT License](LICENSE).

External model weights and third-party software remain subject to their respective licenses.

---

**ArgumentScope**

*Evaluating not only whether language models reach the right conclusions, but whether their judgments remain stable when the language surrounding those conclusions changes.*
