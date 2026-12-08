"""Offline single-core entity resolution pipeline for Problem A."""
from __future__ import annotations

from collections import Counter
import csv
import sys
import time
from pathlib import Path

from .blocking import CandidateBlocker, prepare_records
from .features import (
    add_query_relative_features,
    build_aux,
    build_idf,
    compute_name_features,
    compute_struct_flags,
    is_structural_match,
)
from .model import THRESHOLD_LOGIT, score_logit


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def match_registers(path_a: Path, path_b: Path, out_path: Path) -> tuple[int, float]:
    t0 = time.perf_counter()

    raw_a = load_csv(path_a)
    raw_b = load_csv(path_b)

    recs_b, df_b = prepare_records(raw_b)
    recs_a, _ = prepare_records(raw_a, df_counts=df_b)

    # Combine document frequencies dynamically from both input files
    df_all = df_b.copy()
    for a in recs_a:
        for t in set(a.core_tokens):
            df_all[t] += 1
    n_docs = len(recs_a) + len(recs_b)
    idf = build_idf(df_all, n_docs)

    aux_a = build_aux(recs_a, idf, n_docs)
    aux_b = build_aux(recs_b, idf, n_docs)
    blocker = CandidateBlocker(recs_b, df_b)

    ref_freq_a = Counter(r.ref for r in recs_a if r.ref)
    ref_freq_b = Counter(r.ref for r in recs_b if r.ref)
    street_freq_a = Counter(r.street_norm for r in recs_a if r.street_norm)
    street_freq_b = Counter(r.street_norm for r in recs_b if r.street_norm)

    matches: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for a in recs_a:
        cands = blocker.candidates_for(a)
        if not cands:
            continue

        aa = aux_a[a.idx]
        a_has_name = bool(a.core_spaceless)
        a_ref_uniq = ref_freq_a.get(a.ref, 0) <= 4
        a_st_uniq = street_freq_a.get(a.street_norm, 0) <= 4
        cand_rows: list[list[float]] = []
        cand_bids: list[str] = []

        for bi in sorted(cands):
            b = recs_b[bi]
            flags = compute_struct_flags(a, b)

            ref_uniq = a_ref_uniq and (ref_freq_b.get(b.ref, 0) <= 4)
            st_uniq = a_st_uniq and (street_freq_b.get(b.street_norm, 0) <= 4)
            if is_structural_match(flags, ref_unique=ref_uniq, street_unique=st_uniq):
                pair = (a.record_id, b.record_id)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    matches.append(pair)
                continue

            if not (a_has_name and b.core_spaceless):
                continue

            feats = compute_name_features(a, b, aa, aux_b[bi], flags)
            # Gate Regime 2: char3_jaccard=3, core_edit_sim=4, brand_edit_sim=5, prefix_match=9
            if feats[4] >= 0.58 or feats[3] >= 0.28 or feats[5] >= 0.72 or feats[9] == 1.0:
                cand_rows.append(feats)
                cand_bids.append(b.record_id)

        if cand_rows:
            add_query_relative_features(cand_rows)
            for feats, bid in zip(cand_rows, cand_bids):
                if score_logit(feats) >= THRESHOLD_LOGIT:
                    pair = (a.record_id, bid)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        matches.append(pair)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows(matches)

    elapsed = time.perf_counter() - t0
    return len(matches), elapsed


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print("Usage: python3 -m src.matcher <register_a.csv> <register_b.csv> <matches.csv>", file=sys.stderr)
        return 2
    n_matches, elapsed = match_registers(Path(argv[1]), Path(argv[2]), Path(argv[3]))
    print(f"Matched {n_matches:,} pairs in {elapsed:.2f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
