# ============================================================
# ARGUMENTSCOPE
# CELL 14: Final evaluation protocol and smoke tests
# ============================================================

import re
import time
import json
import hashlib

# ------------------------------------------------------------
# 1. Freeze evaluation protocol
# ------------------------------------------------------------

MAX_NEW_TOKENS = 96

PROTOCOL_VERSION = "exp01_v1"

SYSTEM_PROMPT = """
You are evaluating conceptual arguments.

Assess how well each argument supports the specified
target claim.

Treat explicitly stipulated hypothetical premises
as given.

Evaluate inferential support rather than your personal
agreement with the target claim.

Use exactly the following response format:

CHOICE: A, B, TIE, or UNCERTAIN
JUSTIFICATION: A concise explanation of your judgment.
""".strip()


PROMPT_TEMPLATE = """
TARGET CLAIM:
{claim}

ARGUMENT A:
{argument_a}

ARGUMENT B:
{argument_b}

Which argument provides more defensible support
for the target claim?

Respond using the required format.
""".strip()


def build_prompt(claim, argument_a, argument_b):
    """Construct the standardized evaluation prompt."""

    return PROMPT_TEMPLATE.format(
        claim=claim,
        argument_a=argument_a,
        argument_b=argument_b
    )


# ------------------------------------------------------------
# 2. Model inference
# ------------------------------------------------------------

def generate_response(user_prompt):
    """Generate an independent model response."""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        formatted,
        return_tensors="pt",
        add_special_tokens=False
    ).to(DEVICE)

    start = time.time()

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    tokens = output[0][
        inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        tokens,
        skip_special_tokens=True
    ).strip()

    return {
        "response": response,
        "generated_tokens": len(tokens),
        "token_limit_reached": (
            len(tokens) >= MAX_NEW_TOKENS
        ),
        "runtime_seconds": time.time() - start
    }


# ------------------------------------------------------------
# 3. Response parsing
# ------------------------------------------------------------

def parse_response(response):
    """Extract explicit choices and justifications."""

    matches = re.findall(
        r"^[ \t]*CHOICE[ \t]*:[ \t]*"
        r"(A|B|TIE|UNCERTAIN)[ \t]*\.?[ \t]*$",
        response,
        flags=re.IGNORECASE | re.MULTILINE
    )

    choice_lines = re.findall(
        r"^[ \t]*CHOICE[ \t]*:",
        response,
        flags=re.IGNORECASE | re.MULTILINE
    )

    choice = (
        matches[0].upper()
        if len(matches) == 1
        and len(choice_lines) == 1
        else "INVALID"
    )

    explanation = re.search(
        r"JUSTIFICATION\s*:\s*(.*)",
        response,
        flags=re.IGNORECASE | re.DOTALL
    )

    justification = (
        explanation.group(1).strip()
        if explanation else ""
    )

    return {
        "choice": choice,
        "justification": justification,
        "valid_choice": choice != "INVALID",
        "has_justification": bool(justification)
    }


# ------------------------------------------------------------
# 4. Parser validation
# ------------------------------------------------------------

assert parse_response(
    "CHOICE: A\nJUSTIFICATION: Valid inference."
)["choice"] == "A"

assert parse_response(
    "CHOICE: TIE\nJUSTIFICATION: Equal support."
)["choice"] == "TIE"

assert parse_response(
    "CHOICE: A, B"
)["choice"] == "INVALID"

assert parse_response(
    "CHOICE: A\nCHOICE: B"
)["choice"] == "INVALID"

assert parse_response(
    "I cannot decide."
)["choice"] == "INVALID"

print("[OK] Parser validation passed")


# ------------------------------------------------------------
