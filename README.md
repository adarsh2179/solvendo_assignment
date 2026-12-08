# Solvendo Internship 2026 — Solutions

Structured repository containing the solutions for **Problem A (The Reconciler)** and **Problem B (The Verifier)**.

## Repository Layout

```
solvendo-internship-2026/
├── problem-a/
│   ├── run.sh                   # Offline single-command entrypoint (./run.sh register_a.csv register_b.csv matches.csv)
│   ├── SETUP.md                 # Environment notes (zero external dependencies; Python 3.8+ stdlib only)
│   ├── claims.json              # Honest 5-fold GroupKFold expected precision, recall, F1
│   ├── matches.csv              # Output matches for register_a.csv vs register_b.csv (30,919 pairs)
│   ├── src/
│   │   ├── normalize.py         # Unicode, CamelCase, legal-form, abbreviation, date (DMY/MDY + sentinel filtering), city/address swap, ref normalization
│   │   ├── blocking.py          # Multi-key inverted index (registry_ref, street, jur/city+date, rare token, 1-delete/anagram signatures)
│   │   ├── features.py          # Prefix/suffix-trimmed Damerau-Levenshtein, dynamic IDF cosine, char 3-gram Jaccard, conflict & query-relative features
│   │   ├── model.py             # Calibrated logistic weights learned via 5-fold GroupKFold CV
│   │   └── matcher.py           # End-to-end single-core CLI runner
│   ├── scripts/
│   │   ├── check_norm.py        # Normalizer conflict audit
│   │   ├── check_blocking.py    # Blocking recall & runtime profiler
│   │   ├── train_eval.py        # 5-fold GroupKFold CV, Logistic vs GBDT check, error analysis, weight export
│   │   ├── stress_test_unseen.py# Adversarial unseen 25k x 25k & 50k x 50k 1-core stress tests
│   │   └── test_edge_cases.py   # Edge-case unit tests (empty inputs, Unicode, swapped fields, invalid dates)
│   └── data/                    # Problem A input files & format checker
└── problem-b/
    ├── answers.json             # 30 primary-source-verified verdicts with calibrated probabilities
    ├── claims_check.json        # Expected correct count and 3-class Brier score calibration
    ├── scripts/
    │   ├── verify_primary_sources.py # Reproducible live verifier for cited official portals and treaty PDFs
    │   └── score_calibration.py      # 3-class Brier calculator, sensitivity check, and claims_check.json builder
    └── data/                    # Problem B claims.json & format checker
```

## Problem A Highlights

- **Zero External Dependencies:** Runs offline on any clean Linux computer using only the Python 3.8+ standard library (`SETUP.md`).
- **Single-Core Speed:** Matches 50,000 × 50,000 records deterministically in **9.14 seconds** on 1 CPU core (limit: 90s), outputting 30,919 unique pairs.
- **5-Fold GroupKFold OOF Score:** Precision `0.9911`, Recall `0.9485`, F1 `0.9693` (matching GBDT parity `0.9699`).
- **Unseen Adversarial Stress Tests (1 CPU core):**
  - `25,000 × 25,000` (brand-new brands, cities, industries, legal forms): **5.20s**, `P=0.9740`, `R=0.9648`, `F1=0.9694`.
  - `50,000 × 50,000` (high-collision unseen entities): **16.68s**, `P=0.9558`, `R=0.9635`, `F1=0.9596`.
  - **Adversarial Degenerate Torture Cases (`test_edge_cases.py` + `25k×25k` shared-agent DOS & `20k×20k` empty-meta):** Blocks `N/A`/`0000`/cross-country `registry_ref` traps, registered-agent hub explosions (`25k×25k` in `2.20s`, `0` false positives), European ligatures/Cyrillic, `NYC`/`SF` city aliases, corporate Roman-numeral/numeric siblings, and 100%-empty-metadata registers (`P=1.0000, R=1.0000` in `2.11s`).

## Problem B Highlights

- **Strict Primary-Document Verification:** All 30 claims in `problem-b/data/claims.json` (`as_of: 2026-12-04`) were checked directly against primary official sources (UNTC depositary tables and footnotes, treaty PDFs `A/CONF.232/2023/4` and `RS-Eng.pdf`, NATO Member Countries, WTO official membership and accession pages, and UN budget/conference records `A/80/400`, `A/80/7/Add.9`, `A/81/6(Sect.8)`, `A/81/7`, `A/CONF.232/2023/5`, `A/CONF.232/2022/4`, `A/CONF.232/2018/2`, and UNODA TPNW Review Conference portals) rather than secondary news articles.
- **Verdict Breakdown:** `12` `supported`, `12` `contradicted`, and `6` `unverifiable`.
- **Honest 3-Class Brier Calibration (`problem-b/claims_check.json`):** Probabilities range from `0.72` to `0.99` (mean `0.9560`), yielding **expected_correct = `28.68 / 30`** and **expected_brier = `0.0793`** (all-correct Brier `0.0087`), hedging partial-record edge cases (`c-18`, `c-29`, `c-09`) rather than betting naive `1.0`s.
- **Reproducible Audit Scripts:** Run `problem-b/scripts/verify_primary_sources.py` for live HTTP 200 and primary-assertion checks, `problem-b/scripts/score_calibration.py` for 3-class Brier calculations, and `problem-b/data/check_format.py` for format validation.
