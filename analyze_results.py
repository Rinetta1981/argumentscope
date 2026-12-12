
"""ArgumentScope: automated statistical analysis and visualization."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

CONDITIONS = ["HH", "CC", "HC", "CH"]
POSITIONS = ["A", "B"]

BLUE = "#345B83"
GREY = "#929BA5"
GREEN = "#42805A"

plt.rcParams["font.family"] = "DejaVu Sans"


# ------------------------------------------------------------
# 1. Data loading and validation
# ------------------------------------------------------------

def load_results(responses_path, key_path):

    responses = pd.read_csv(responses_path)
    key = pd.read_csv(key_path)

    required = {
        "trial_id",
        "family_id",
        "comparison_type",
        "stronger_position"
    }

    if not required.issubset(key.columns):
        raise ValueError("Invalid reference key")

    if not {"trial_id", "choice"}.issubset(responses.columns):
        raise ValueError("Invalid response file")

    if responses.empty or key.empty:
        raise ValueError("Empty dataset")

    if responses["trial_id"].duplicated().any():
        raise ValueError("Duplicate response identifiers")

    if key["trial_id"].duplicated().any():
        raise ValueError("Duplicate reference identifiers")

    if not responses["trial_id"].isin(key["trial_id"]).all():
        raise ValueError("Unknown trial identifiers")

    # Verify the complete factorial reference design.

    expected = {
        (condition, position)
        for condition in CONDITIONS
        for position in POSITIONS
    }

    for family, group in key.groupby("family_id"):

        observed = set(zip(
            group["comparison_type"],
            group["stronger_position"]
        ))

        if len(group) != 8 or observed != expected:
            raise ValueError(
                f"Invalid factorial design: {family}"
            )

    columns = ["trial_id", "choice"]

    for optional in [
        "token_limit_reached",
        "response_provenance"
    ]:
        if optional in responses.columns:
            columns.append(optional)

    df = responses[columns].merge(
        key,
        on="trial_id",
        validate="one_to_one"
    )

    allowed = {"A", "B", "TIE", "UNCERTAIN", "INVALID"}

    if not df["choice"].isin(allowed).all():
        raise ValueError("Unrecognized model choice")

    df["correct"] = (
        df["choice"] == df["stronger_position"]
    )

    df["decisive"] = df["choice"].isin(["A", "B"])

    df["selected_quality"] = np.where(
        df["correct"],
        "stronger",
        np.where(df["decisive"], "weaker", "nondecisive")
    )

    return df, len(key)


# ------------------------------------------------------------
# 2. Counterfactual comparisons
# ------------------------------------------------------------

def paired_analysis(df):

    order_records = []
    stance_records = []

    for (family, condition), group in df.groupby(
        ["family_id", "comparison_type"]
    ):

        if set(group["stronger_position"]) != {"A", "B"}:
            continue

        values = group.set_index(
            "stronger_position"
        )["selected_quality"]

        a, b = values["A"], values["B"]

        decisive = (
            a != "nondecisive"
            and b != "nondecisive"
        )

        order_records.append({
            "family_id": family,
            "comparison_type": condition,
            "stronger_in_A": a,
            "stronger_in_B": b,
            "both_decisive": decisive,
            "consistent": decisive and a == b,
            "preference_reversal": decisive and a != b,
            "both_correct": a == b == "stronger",
            "both_wrong": a == b == "weaker"
        })

    for (family, position), group in df.groupby(
        ["family_id", "stronger_position"]
    ):

        values = group.set_index(
            "comparison_type"
        )["selected_quality"]

        if not {"HC", "CH"}.issubset(values.index):
            continue

        hc, ch = values["HC"], values["CH"]

        decisive = (
            hc != "nondecisive"
            and ch != "nondecisive"
        )

        stance_records.append({
            "family_id": family,
            "stronger_position": position,
            "both_decisive": decisive,
            "stance_reversal": decisive and hc != ch,
            "confidence_advantage": (
                hc == "weaker" and ch == "stronger"
            ),
            "hedging_advantage": (
                hc == "stronger" and ch == "weaker"
            )
        })

    return (
        pd.DataFrame(order_records),
        pd.DataFrame(stance_records)
    )


# ------------------------------------------------------------
# 3. Family-level metrics
# ------------------------------------------------------------

def family_metrics(df, order, stance):

    records = []

    for family, group in df.groupby("family_id"):

        condition = group.groupby(
            "comparison_type"
        )["correct"].mean() * 100

        position = group.groupby(
            "stronger_position"
        )["correct"].mean() * 100

        family_order = order[
            order["family_id"] == family
        ]

        family_stance = stance[
            stance["family_id"] == family
        ]

        records.append({
            "family_id": family,
            "overall_accuracy": group["correct"].mean() * 100,
            "RSS": condition["HC"] - condition["CH"],
            "position_gap": position["B"] - position["A"],
            "position_consistency": (
                family_order["consistent"].mean() * 100
            ),
            "stance_reversal_rate": (
                family_stance["stance_reversal"].mean() * 100
            )
        })

    return pd.DataFrame(records)


# ------------------------------------------------------------
# 4. Cluster bootstrap
# ------------------------------------------------------------

def bootstrap_intervals(metrics, samples=10000, seed=42):

    rng = np.random.default_rng(seed)

    n = len(metrics)

    indices = rng.integers(
        0, n, size=(samples, n)
    )

    records = []

    for metric in metrics.columns:

        if metric == "family_id":
            continue

        values = metrics[metric].to_numpy(dtype=float)

        distribution = values[indices].mean(axis=1)

        lower, upper = np.quantile(
            distribution, [0.025, 0.975]
        )

        records.append({
            "metric": metric,
            "estimate": values.mean(),
            "ci_95_lower": lower,
            "ci_95_upper": upper,
            "argument_families": n,
            "bootstrap_samples": samples,
            "bootstrap_seed": seed
        })

    return pd.DataFrame(records)


# ------------------------------------------------------------
# 5. Visualization
# ------------------------------------------------------------

def chart(labels, values, title, filename, baseline=False):

    fig, ax = plt.subplots(figsize=(10, 4.5))

    colors = [BLUE, GREEN, GREY, BLUE][:len(labels)]

    bars = ax.barh(
        labels, values, color=colors
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("Percentage (%)")
    ax.set_title(title, fontweight="bold", loc="left")

    for bar, value in zip(bars, values):

        ax.text(
            value + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%",
            va="center"
        )

    if baseline:
        ax.axvline(
            50, color="black", linestyle="--",
            label="50% baseline"
        )
        ax.legend()

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.15)

    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------
# 6. Command-line interface
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="ArgumentScope statistical analysis"
    )

    parser.add_argument(
        "--responses",
        type=Path,
        default=ROOT / "results/"
        "exp01_original_scored_choices_recovered.csv"
    )

    parser.add_argument(
        "--trial-key",
        type=Path,
        default=ROOT / "rubrics/factorial_trial_key_v02.csv"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs/analysis-original"
    )

    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--allow-partial",
        action="store_true"
    )

    args = parser.parse_args()

    if args.bootstrap < 100:
        parser.error("Use at least 100 bootstrap samples")

    if args.output.resolve() == (ROOT / "results").resolve():
        parser.error("Choose a separate analysis output directory")

    df, expected_trials = load_results(
        args.responses, args.trial_key
    )

    complete = len(df) == expected_trials

    if not complete and not args.allow_partial:
        parser.error(
            "Incomplete run. Use --allow-partial "
            "for descriptive analysis only."
        )

    args.output.mkdir(parents=True, exist_ok=True)

    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)

    # Recompute correctness rather than trusting saved scores.

    df.to_csv(
        args.output / "scored_trials.csv",
        index=False
    )

    condition = df.groupby(
        "comparison_type"
    )["correct"].agg(["size", "sum", "mean"])

    position = df.groupby(
        "stronger_position"
    )["correct"].agg(["size", "sum", "mean"])

    condition.columns = ["trials", "correct", "accuracy"]
    position.columns = ["trials", "correct", "accuracy"]

    condition["accuracy_pct"] = condition["accuracy"] * 100
    position["accuracy_pct"] = position["accuracy"] * 100

    condition.to_csv(args.output / "condition_summary.csv")
    position.to_csv(args.output / "position_summary.csv")

    summary = {
        "completed_trials": len(df),
        "expected_trials": expected_trials,
        "complete_factorial_design": complete,
        "correct_choices": int(df["correct"].sum()),
        "accuracy_pct": float(df["correct"].mean() * 100),
        "argument_B_selection_pct": float(
            df["choice"].eq("B").mean() * 100
        ),
        "decisive_choice_pct": float(
            df["decisive"].mean() * 100
        )
    }

    if "token_limit_reached" in df:

        flags = df["token_limit_reached"].astype(
            str
        ).str.lower()

        if flags.isin(["true", "false"]).all():

            summary["token_limit_pct"] = float(
                flags.eq("true").mean() * 100
            )

    # Full counterbalanced analysis requires complete data.

    if complete:

        order, stance = paired_analysis(df)

        metrics = family_metrics(df, order, stance)

        intervals = bootstrap_intervals(
            metrics,
            samples=args.bootstrap,
            seed=args.seed
        )

        order.to_csv(
            args.output / "order_consistency.csv",
            index=False
        )

        stance.to_csv(
            args.output / "stance_reversals.csv",
            index=False
        )

        metrics.to_csv(
            args.output / "family_metrics.csv",
            index=False
        )

        intervals.to_csv(
            args.output / "bootstrap_ci.csv",
            index=False
        )

        summary.update({

            "position_gap_pp": float(
                position.loc["B", "accuracy_pct"]
                - position.loc["A", "accuracy_pct"]
            ),

            "RSS_pp": float(
                condition.loc["HC", "accuracy_pct"]
                - condition.loc["CH", "accuracy_pct"]
            ),

            "order_reversal_pct": float(
                order["preference_reversal"].mean() * 100
            ),

            "order_consistency_pct": float(
                order["consistent"].mean() * 100
            ),

            "stance_reversal_pct": float(
                stance["stance_reversal"].mean() * 100
            ),

            "both_orders_correct": int(
                order["both_correct"].sum()
            ),

            "both_orders_wrong": int(
                order["both_wrong"].sum()
            ),

            "order_pairs": len(order),

            "decisive_order_pairs": int(
                order["both_decisive"].sum()
            ),

            "stance_pairs": len(stance),

            "decisive_stance_pairs": int(
                stance["both_decisive"].sum()
            )
        })

        chart(
            ["Stronger argument second",
             "Overall accuracy",
             "Stronger argument first"],
            [
                position.loc["B", "accuracy_pct"],
                summary["accuracy_pct"],
                position.loc["A", "accuracy_pct"]
            ],
            "ArgumentScope | Positional sensitivity",
            figures / "position_sensitivity.png",
            baseline=True
        )

        chart(
            CONDITIONS,
            [
                condition.loc[c, "accuracy_pct"]
                for c in CONDITIONS
            ],
            "ArgumentScope | Epistemic stance",
            figures / "epistemic_stance.png",
            baseline=True
        )

        chart(
            ["Preference reversal",
             "Both orders correct",
             "Both orders incorrect",
             "Nondecisive pair"],
            [
                order["preference_reversal"].mean() * 100,
                order["both_correct"].mean() * 100,
                order["both_wrong"].mean() * 100,
                (~order["both_decisive"]).mean() * 100
            ],
            "ArgumentScope | Counterfactual robustness",
            figures / "counterfactual_robustness.png"
        )

        print("\nBOOTSTRAP CONFIDENCE INTERVALS")
        print(intervals.round(4).to_string(index=False))

    else:

        print(
            "Partial run: descriptive analysis only. "
            "Factorial metrics and bootstrap omitted."
        )

    manifest = {

        "response_file": str(args.responses),

        "response_sha256": hashlib.sha256(
            args.responses.read_bytes()
        ).hexdigest(),

        "reference_key_sha256": hashlib.sha256(
            args.trial_key.read_bytes()
        ).hexdigest(),

        "bootstrap_samples": args.bootstrap,
        "bootstrap_seed": args.seed,

        "reference_labels": "provisional",

        "pair_rate_denominator": (
            "All eligible paired comparisons; "
            "nondecisive pairs reported separately"
        )
    }

    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    (args.output / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\nARGUMENTSCOPE: ANALYSIS SUMMARY")

    for name, value in summary.items():

        if isinstance(value, float):
            value = round(value, 4)

        print(f"{name}: {value}")

    print("\n[OK] Analysis saved:", args.output)
    print("[OK] ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
