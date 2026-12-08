# Solvendo Internship 2026 — Solutions

Structured repository containing the solution for **Problem A (The Reconciler)** and workspace for **Problem B (The Verifier)**.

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
    └── data/                    # Problem B claims.json & format checker (next step)
```

## Problem A Highlights

- **Zero External Dependencies:** Runs offline on any clean Linux computer using only the Python 3.8+ standard library (`SETUP.md`).
- **Single-Core Speed:** Matches 50,000 × 50,000 records in **22.00 seconds** on 1 CPU core (limit: 90s), outputting 30,919 unique pairs.
- **5-Fold GroupKFold OOF Score:** Precision `0.9930`, Recall `0.9472`, F1 `0.9696` (and `0.9693` F1 after short-name/BOM hardening; matching GBDT parity `0.9699`).
- **Unseen Adversarial Stress Tests (1 CPU core):**
  - `25,000 × 25,000` (brand-new brands, cities, industries, legal forms): **11.37s**, `P=0.9740`, `R=0.9648`, `F1=0.9694`.
  - `50,000 × 50,000` (high-collision unseen entities): **27.52s**, `P=0.9558`, `R=0.9634`, `F1=0.9596`.
