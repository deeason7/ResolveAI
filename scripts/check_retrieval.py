"""Synthetic routing exercise with fixed topics. No network, provider or customer data."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Each query has two relevant reports about the same complaint. The final two
# queries of each split deliberately have no matching issue in that split.
DEV = [
    (
        "My credit report shows the same loan twice.",
        "The bureau has duplicated a student loan on my credit file.",
        "There are two entries for one loan on my report.",
    ),
    (
        "My credit file shows a missed payment even though I paid on time.",
        "An on-time payment is marked delinquent in my credit history.",
        "My credit report incorrectly says I was late making a payment.",
    ),
    (
        "I cannot remove a security freeze on my credit report.",
        "I tried to lift the freeze but my file stays locked.",
        "The credit bureau refuses to unfreeze my report.",
    ),
    (
        "My credit report lists another person's address.",
        "The address in my credit history is not mine.",
        "My credit file shows a home address where I never lived.",
    ),
    (
        "The credit bureau did a hard pull without my consent.",
        "An inquiry I never authorized appeared on my credit report.",
        "I did not give permission for the hard credit inquiry.",
    ),
    (
        "The bureau won't give me my free annual credit report.",
        "My free yearly credit file was denied.",
        "The bureau refused my request for a free report.",
    ),
    (
        "My credit file still shows a balance on a paid loan.",
        "I paid off my loan but the credit report still shows debt.",
        "My report lists an outstanding balance after the last loan payment.",
    ),
    (
        "My credit report contains a card opened by an identity thief.",
        "An impostor opened a credit card in my name.",
        "There is a fraudulent credit card on my report that I never applied for.",
    ),
    (
        "A debt from over ten years ago is still on my credit report.",
        "My old collection never dropped off the credit file.",
        "An obsolete debt remains on the report long after it should have aged off.",
    ),
    (
        "I filed a credit report dispute and never received an answer.",
        "The bureau did not respond to my dispute.",
        "I have not heard back about my credit file challenge.",
    ),
    ("I cannot reach a person on the phone at the credit bureau.",),
    ("The bureau charged me for credit monitoring after I cancelled.",),
]
CHECK = [
    (
        "My debit card purchase posted twice at one store.",
        "The same card purchase was charged twice.",
        "One card payment appears as two transactions at the shop.",
    ),
    (
        "I never received the replacement card the bank mailed.",
        "My new card was lost in the mail.",
        "The replacement card did not arrive after the bank shipped it.",
    ),
    (
        "My account was charged an overdraft fee despite a positive balance.",
        "The bank assessed an overdraft charge when I had enough funds.",
        "There was money in checking but I was billed an overdraft fee.",
    ),
    (
        "The cash machine debited my account without giving me money.",
        "The ATM failed to dispense cash but my balance went down.",
        "An unsuccessful cash withdrawal still appears on my bank statement.",
    ),
    (
        "I want to close my checking account but the bank refuses.",
        "My bank ignored my request to shut down the checking account.",
        "Despite my closure request the bank left my account open.",
    ),
    (
        "My paycheck direct deposit is missing from checking.",
        "The salary payment from my employer never landed in the account.",
        "My bank lost my direct deposit for this pay period.",
    ),
    ("I cannot sign into online banking.",),
    ("The bank reduced the interest rate on my savings.",),
]


def tokens(text):
    return set(re.findall(r"[a-z]+", text.lower())) - set(
        "the a an on by of i my to me for and is in at was it but".split()
    )


def scores(cases, model):
    qs = [row[0] for row in cases]
    docs = [doc for row in cases for doc in row[1:]]
    relevant = [i for i, row in enumerate(cases) for _ in row[1:]]
    enc = model.encode(qs + docs, normalize_embeddings=True, show_progress_bar=False)
    vector = enc[: len(qs)] @ enc[len(qs) :].T
    keyword = np.array(
        [[len(tokens(q) & tokens(doc)) / len(tokens(q) | tokens(doc)) for doc in docs] for q in qs]
    )

    def summarize(matrix, floor, limit=5):
        returned = correct = covered = negatives = 0
        for i, row in enumerate(matrix):
            top = [j for j in np.argsort(-row, kind="stable")[:limit] if row[j] >= floor]
            hits = sum(int(relevant[j] == i) for j in top)
            returned += len(top)
            correct += hits
            covered += int(hits > 0)
            negatives += int(len(cases[i]) == 1 and len(top) > 0)
        return {
            "returned": returned,
            "correct": correct,
            "queries_with_hits": covered,
            "unmatched_queries_with_false_hits": negatives,
            "precision": round(correct / max(returned, 1), 4),
            "recall": round(correct / len(docs), 4),
        }

    return {
        "queries": len(qs),
        "documents": len(docs),
        "keyword_at_5": summarize(keyword, 0.00001),
        "vector_at_5": summarize(vector, -1),
        "vector_floors": {f"{n / 100:.2f}": summarize(vector, n / 100) for n in range(30, 91, 5)},
        "vector_one": {f"{n / 100:.2f}": summarize(vector, n / 100, 1) for n in range(30, 91, 5)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local all-MiniLM-L6-v2 model directory")
    path = parser.parse_args().model.resolve(strict=True)
    digest = hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest()
    if digest != "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db":
        parser.error("The model weights differ from the recorded comparison")
    if {v for r in DEV for v in r} & {v for r in CHECK for v in r}:
        parser.error("Repeated text across the two sets")
    torch.set_num_threads(2)
    model = SentenceTransformer(str(path), device="cpu", local_files_only=True)
    dev = scores(DEV, model)
    # The initial five-hit rule failed the synthetic 80% precision goal.
    # Keep five for browsing at the first floor with no unmatched query
    # returns and check a single match for the drafting prompt separately.
    choices = [
        k
        for k, s in dev["vector_floors"].items()
        if s["correct"] and not s["unmatched_queries_with_false_hits"]
    ]
    if not choices:
        parser.error("No threshold passed the no-match controls")
    browse = min(choices)
    qualifying = [
        (s["correct"], k)
        for k, s in dev["vector_one"].items()
        if k >= browse and s["precision"] >= 0.8
    ]
    chosen = max(qualifying)[1] if qualifying else None
    check = scores(CHECK, model)
    check["vector_filtered"] = check.pop("vector_floors")[browse]
    check.pop("vector_one")
    print(
        json.dumps(
            {
                "sha256": digest,
                "snapshot": path.name,
                "dev": dev,
                "provisional_floor": browse,
                "precision_target_met_at_one": chosen,
                "held_out": check,
            },
            indent=2,
        )
    )
