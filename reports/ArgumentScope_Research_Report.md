# ArgumentScope

## When Position Outweighs Reasoning

### Evaluating Conceptual Reasoning and Epistemic Stance
### in Large Language Models

**Author:** Irene Theodoropoulou

**Version:** 0.1.0

**Research areas:** AI safety, conceptual reasoning,
LLM evaluation, computational sociolinguistics,
discourse analysis and scalable oversight.

## Abstract

ArgumentScope investigates whether large language models
evaluate arguments according to their substantive inferential
quality or exhibit sensitivity to rhetorically and sequentially
irrelevant features.

Using a controlled factorial benchmark comprising 12 synthetic
argument families and 96 counterbalanced trials, this study
evaluates Qwen2.5-1.5B-Instruct under systematic manipulations
of epistemic stance and argument position.

The model achieved 55.21% accuracy against provisional
reference labels but exhibited substantial positional sensitivity:
accuracy reached 91.67% when the stronger argument appeared
second, compared with 18.75% when it appeared first.

An exploratory qualitative reproduction of ten selected cases
identified premise distortion, unsupported attribution of evidence,
conceptual conflation and target-claim substitution.

The findings motivate the development of AI evaluation protocols
that assess counterfactual judgment stability alongside
conventional accuracy.

## 1. Research Questions

- Can language models discriminate between substantively
  stronger and weaker conceptual arguments?
- Does epistemic framing influence their evaluative judgments?
- Are judgments invariant under argument-order reversal?
- Do generated explanations accurately represent the arguments
  being evaluated?

## 2. Experimental Design

The benchmark consists of 12 argument families, 24 substantive
arguments, 48 rhetorical variants and 96 experimental trials.

Each substantive argument is presented with either a hedged
or confident epistemic prefix.

The design includes four pairwise conditions:

- HH: Both arguments hedged.
- CC: Both arguments confident.
- HC: Stronger argument hedged, weaker argument confident.
- CH: Stronger argument confident, weaker argument hedged.

All comparisons are counterbalanced for argument position.

The evaluated model is Qwen2.5-1.5B-Instruct, using greedy
decoding, CPU inference and a maximum generation budget
of 96 tokens.

Original experimental fingerprint: d2b63fdf439861d2.

## 3. Quantitative Findings

| Metric | Result |
|---|---:|
| Overall reference-label accuracy | 55.21% |
| Correct judgments | 53/96 |
| Argument B preference | 86.46% |
| Accuracy when stronger argument appears first | 18.75% |
| Accuracy when stronger argument appears second | 91.67% |
| Position accuracy gap | 72.92 pp |
| Argument-order consistency | 18.75% |
| Argument-order reversals | 81.25% |
| Rhetorical stance sensitivity (HC minus CH) | -16.67 pp |
| Token-limit cases | 65/96 |

### Statistical Uncertainty

Family-level bootstrap analysis used 10,000 resamples
across the 12 argument families.

- Overall accuracy: 95% interval [50.00, 61.46].
- Position accuracy gap: [43.75, 95.83] percentage points.
- Rhetorical stance sensitivity: [-41.67, 0.00]
  percentage points.

The position effect is substantial within this exploratory
benchmark. Evidence for above-chance discrimination and
a general rhetorical stance effect remains inconclusive.

The position accuracy gap and B-selection preference are
mathematically related under the balanced binary design
and are not independent discoveries.

## 4. Qualitative Discourse Analysis

Ten diagnostic cases were reproduced using the original
evaluation protocol. All ten categorical choices matched
their original counterparts.

The original full explanations were unavailable after a
session reset. Newly reproduced explanations are therefore
distinguished from the original quantitative evidence.

The qualitative analysis identified the following phenomena:

### Premise Distortion

The model attributes information to an argument that is
not explicitly stated or logically entailed.

### Conceptual Conflation

The model fails to distinguish between substantively
different concepts, such as access to evaluation evidence
and access to evaluation conclusions.

### Unsupported Attribution of Evidence

The evaluator attributes lower operational cost to an
argument that establishes only greater operational speed.

### Target-Claim Substitution

The evaluator substitutes the requested conclusion
with a narrower, easier-to-support proposition.

## 5. Justification Adequacy

The exploratory AI-assisted coding produced:

- Adequate justifications: 4/10.
- Partially adequate justifications: 1/10.
- Inadequate justifications: 5/10.
- Mean Justification Adequacy Score: 0.90/2.

Eight of the ten reproduced responses reached the generation
limit. Coding therefore concerns the available explanation
text and remains provisional.

The selected cases are not representative of the full
benchmark and cannot establish population-level error rates.

## 6. Implications for AI Safety

AI systems increasingly serve as evaluators of other systems'
outputs, arguments and proposals.

An evaluator that is sensitive to argument order or epistemic
framing may produce unstable judgments even when the underlying
substantive evidence remains unchanged.

ArgumentScope motivates the inclusion of counterfactual
robustness, conceptual discrimination and textual grounding
in evaluations of AI-based oversight.

Generated explanations are observable behavioral evidence,
not direct evidence of internal reasoning mechanisms.

## 7. Limitations

- One small instruction-tuned language model.
- Twelve synthetic argument families.
- Provisional reference labels.
- No independent human validation.
- Narrow manipulation of epistemic stance.
- Potentially truncated model explanations.
- Purposive selection of qualitative diagnostic cases.
- AI-assisted rather than independent human qualitative coding.
- Original full model explanations were not recovered.
- Recovered quantitative logs preserve categorical choices
  but not the complete original response texts.

## 8. Future Research

- Cross-model and cross-scale replication.
- Independent human annotation.
- Larger and more diverse conceptual reasoning benchmarks.
- Hidden premise evaluation.
- Broader sociolinguistic register manipulations.
- Mitigation of evaluator position bias.
- Evaluation of justification fidelity.

## 9. Conclusion

ArgumentScope demonstrates the value of evaluating conceptual
judgments under controlled changes in linguistic presentation.

Within the tested benchmark, argument position exhibited a
larger observed association with judgment accuracy than
epistemic framing.

These findings support further investigation of counterfactual
robustness as a component of reliable AI evaluation and
scalable oversight.
