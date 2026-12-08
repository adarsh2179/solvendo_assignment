"""Compute exact 3-class Brier score expectations, run sanity checks, and generate claims_check.json."""
import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ANSWERS_PATH = BASE_DIR / "answers.json"
CLAIMS_PATH = BASE_DIR / "data" / "claims.json"
CLAIMS_CHECK_PATH = BASE_DIR / "claims_check.json"


def brier_if_right(c: float) -> float:
    return 1.5 * (1.0 - c) ** 2


def brier_if_wrong(c: float) -> float:
    return (3.0 * c ** 2 + 1.0) / 2.0


def expected_brier_item(c: float) -> float:
    return c * brier_if_right(c) + (1.0 - c) * brier_if_wrong(c)


def main() -> int:
    answers = json.loads(ANSWERS_PATH.read_text(encoding="utf-8"))
    claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    assert len(answers) == len(claims) == 30, f"Expected 30 items, got {len(answers)}/{len(claims)}"

    counts = Counter(a["verdict"] for a in answers)
    confs = [a["confidence"] for a in answers]

    exp_correct = sum(confs)
    exp_brier = sum(expected_brier_item(c) for c in confs) / len(confs)
    brier_all_right = sum(brier_if_right(c) for c in confs) / len(confs)

    # Check sensitivity if nuanced items (c-18, c-29, c-09) flip
    brier_map = {a["claim_id"]: a["confidence"] for a in answers}
    slip_c18 = (sum(brier_if_right(c) for cid, c in brier_map.items() if cid != "c-18") + brier_if_wrong(brier_map["c-18"])) / 30.0
    slip_c18_c29 = (
        sum(brier_if_right(c) for cid, c in brier_map.items() if cid not in {"c-18", "c-29"})
        + brier_if_wrong(brier_map["c-18"])
        + brier_if_wrong(brier_map["c-29"])
    ) / 30.0

    print("Verdict distribution:", dict(counts))
    print(f"Confidence min={min(confs):.2f}, max={max(confs):.2f}, mean={sum(confs)/len(confs):.4f}")
    print(f"Expected correct (sum c_i): {exp_correct:.2f} / 30 ({exp_correct/30:.2%})")
    print(f"Calibrated expected 3-class Brier: {exp_brier:.4f}")
    print(f"Perfect-verdict Brier (30/30 right): {brier_all_right:.4f}")
    print(f"Sensitivity if c-18 flips (29/30 right): {slip_c18:.4f}")
    print(f"Sensitivity if c-18 & c-29 flip (28/30 right): {slip_c18_c29:.4f}")

    claims_check = {
        "expected_correct": round(exp_correct, 2),
        "expected_brier": round(exp_brier, 4),
        "how_you_measured": (
            f"Each of the 30 claims was audited as of 2026-12-04 against primary official records "
            f"(UNTC depositary tables and footnotes for BBNJ, ATT, TPNW, Rome Statute, and Paris Agreement; "
            f"verbatim treaty PDFs A/CONF.232/2023/4 and RS-Eng.pdf; NATO Member Countries; WTO official accession "
            f"records and countrylib.js; and UN Official Document System budget and conference records A/80/400, "
            f"A/80/7/Add.9, A/81/6(Sect.8), A/81/7, A/CONF.232/2023/5, A/CONF.232/2018/2, and UNODA TPNW RevCon "
            f"filings). Probabilities c_i in [0.72, 0.99] were assigned by evidentiary tier rather than setting 1.0: "
            f"0.99 for immutable verbatim treaty text or fixed founding/entry dates, 0.97-0.98 for live depositary "
            f"or WTO tables checked against 2026-12-04 cutoffs, 0.88-0.94 for clear closed/non-public claims and "
            f"textual attribution nuances (c-09), and 0.72-0.80 for partial-record edge cases (c-18, c-29). "
            f"Summing c_i gives expected_correct = {exp_correct:.2f}/30, and averaging the proper 3-class Brier "
            f"expectation E[Brier_i] = (1 - c_i)*(3*c_i + 1)/2 gives expected_brier = {exp_brier:.4f} "
            f"(best-case 30/30 Brier = {brier_all_right:.4f})."
        ),
    }
    CLAIMS_CHECK_PATH.write_text(json.dumps(claims_check, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {CLAIMS_CHECK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
