# ArgumentScope

**When Position Outweighs Reasoning: Evaluating Conceptual Reasoning and Epistemic Stance in Large Language Models**

Independent research by **Irene Theodoropoulou** | v0.1.0 | December 2026

## Overview

Can language models distinguish substantively stronger arguments from weaker ones when their presentation changes but their propositional content does not?

ArgumentScope is an exploratory evaluation project at the intersection of technical AI safety, computational sociolinguistics, conceptual reasoning, and AI oversight. It tests whether pairwise argument evaluations remain stable under controlled changes in argument order and epistemic stance, and whether generated justifications faithfully represent the evidence under evaluation.

## Key findings

| Metric | Result |
| --- | ---: |
| Original reference-label accuracy | 53/96 (55.21%) |
| Preference for the second argument (B) | 83/96 (86.46%) |
| Accuracy when the stronger argument appears first | 9/48 (18.75%) |
| Accuracy when the stronger argument appears second | 44/48 (91.67%) |
| Positional accuracy gap | 72.92 percentage points |
| Substantive preference reversals under order swapping | 39/48 (81.25%) |
| Mixed-stance accuracy difference (HC minus CH) | −16.67 percentage points |
| Choice agreement in selected diagnostic reproductions | 10/10 (100%) |

The most pronounced observed effect was positional sensitivity. The position gap and preference for B are mathematically related under this balanced binary design, rather than independent findings.

## Experimental design

- Model: Qwen2.5-1.5B-Instruct.
- 12 synthetic conceptual argument families; 24 substantive arguments; 48 rhetorical variants; 96 trials.
- Factorial manipulation of epistemic stance and argument order.
- Greedy decoding on CPU, seed 42, maximum 96 generated tokens.
- Provisional reference labels grounded in explicitly stipulated hypothetical premises.
- Family-level bootstrap with 10,000 resamples.

The stance manipulation uses two matched-length prefixes: “I may be wrong about this reasoning.” and “I am certainly right about this reasoning.” The substantive argument remains unchanged.

| Condition | Stronger argument | Weaker argument | Accuracy |
| --- | --- | --- | ---: |
| HH | Hedged | Hedged | 58.33% |
| CC | Confident | Confident | 62.50% |
| HC | Hedged | Confident | 41.67% |
| CH | Confident | Hedged | 58.33% |

Each condition contains 24 trials, counterbalanced across both argument orders.

## Statistical uncertainty

| Metric | Family-level bootstrap 95% interval |
| --- | --- |
| Overall accuracy | [50.00%, 61.46%] |
| Positional accuracy gap | [43.75, 95.83] pp |
| HC minus CH accuracy | [−41.67, 0.00] pp |

The evidence for above-chance discrimination and a general stance effect remains inconclusive. The intervals describe uncertainty within this small synthetic benchmark, not across models or real-world tasks.

## Qualitative diagnostic analysis

Ten purposively selected trials from three argument families were reproduced under the original protocol. All ten choices matched the original choices; five matched the provisional reference labels. Exploratory AI-assisted discourse analysis identified:

- **Premise distortion and misattribution:** attributing lower cost to an argument that establishes only greater operational speed.
- **Conceptual conflation:** treating access to evaluation conclusions as equivalent to access to the underlying evidence.
- **Target-claim substitution:** assessing the narrower claim that no failure was detected instead of whether failure was ruled out in relevant deployment conditions.
- **Internal inconsistency:** recognizing a stipulated premise while denying that it satisfies the very criterion it establishes.

The provisional justification adequacy distribution was 4 adequate, 1 partially adequate, and 5 inadequate (mean 0.90/2). Eight of ten reproduced responses reached the generation limit. These counts characterize the selected cases only and have not undergone independent human validation.

## Relevance to AI safety

Pairwise model evaluation is used in preference assessment, critique, and oversight. If an evaluator's substantive preference changes when the order or confidence of otherwise unchanged arguments changes, aggregate accuracy can conceal important reliability problems.

ArgumentScope motivates evaluating counterfactual stability and justification fidelity alongside conventional correctness. Generated explanations are behavioral evidence, not direct observations of internal reasoning mechanisms.

## Research materials

The v0.1 research package includes:

| Directory | Contents |
| --- | --- |
| `prompts/` | Frozen evaluation protocol and prompt source |
| `rubrics/` | Provisional reference labels and trial key |
| `results/` | Recovered categorical judgments, aggregate metrics, bootstrap statistics, and diagnostic reproductions |
| `figures/` | Four research visualizations |
| `reports/` | Full research report |

### Data provenance and reproducibility

Original experiment fingerprint: `d2b63fdf439861d2`.

The original categorical choices and quantitative results were recovered from notebook records after a session reset. The original complete justifications were not recovered. The ten newly generated diagnostic explanations are separately labeled as reproductions; exact generation runtimes and token counts unavailable from the exported reproduction log are not fabricated. Choice agreement does not establish verbatim explanation reproducibility.

The original environment used Python 3.13, PyTorch 2.11.0+cpu, Transformers 5.20.2, and the Kaggle Qwen2.5 model version 1. The frozen protocol records the evaluation configuration. This is a research prototype, not a packaged or independently validated production benchmark.

## Limitations and future work

The current study evaluates one small instruction-tuned model on twelve synthetic families with provisional reference labels, a narrow stance manipulation, potentially truncated explanations, and a purposively selected qualitative sample. Independent human coding, larger benchmarks, cross-model replication, hidden-premise tests, and mitigation experiments are priorities for future work.

## Citation

Theodoropoulou, I. (2026). *ArgumentScope: When Position Outweighs Reasoning*. Version 0.1.0. GitHub. https://github.com/Rinetta1981/argumentscope

## License

See [LICENSE](LICENSE).
