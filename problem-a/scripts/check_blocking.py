"""Benchmark blocking recall, candidate count, and single-core speed."""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.blocking import CandidateBlocker, prepare_records


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    t0 = time.perf_counter()
    raw_a = load_csv(ROOT / "data" / "register_a.csv")
    raw_b = load_csv(ROOT / "data" / "register_b.csv")
    t_load = time.perf_counter()

    recs_b, df_b = prepare_records(raw_b)
    recs_a, df_a = prepare_records(raw_a, df_counts=df_b)
    t_prep = time.perf_counter()

    blocker = CandidateBlocker(recs_b, df_b)
    t_idx = time.perf_counter()

    id_to_a = {r.record_id: r for r in recs_a}
    id_to_bidx = {r.record_id: r.idx for r in recs_b}

    with open(ROOT / "data" / "sample_key.csv", newline="", encoding="utf-8") as f:
        pos = [(r["a_record_id"], r["b_record_id"]) for r in csv.DictReader(f) if r["b_record_id"].strip()]

    # Measure blocking recall on sample_key
    sk_cands = {}
    hits = 0
    missed = []
    for aid, bid in pos:
        a = id_to_a[aid]
        if aid not in sk_cands:
            sk_cands[aid] = blocker.candidates_for(a)
        bi = id_to_bidx[bid]
        if bi in sk_cands[aid]:
            hits += 1
        else:
            missed.append((aid, bid))

    # Measure full 50k query time and total candidate pairs
    t_q0 = time.perf_counter()
    total_cands = 0
    max_c = 0
    for a in recs_a:
        cs = blocker.candidates_for(a)
        total_cands += len(cs)
        if len(cs) > max_c:
            max_c = len(cs)
    t_q1 = time.perf_counter()

    print(f"Timing: load={t_load-t0:.2f}s, prep={t_prep-t_load:.2f}s, index={t_idx-t_prep:.2f}s, query_50k={t_q1-t_q0:.2f}s")
    print(f"Total runtime (load+prep+idx+query50k): {(t_q1-t0)-(t_q0-t_idx):.2f}s")
    print(f"Candidates across 50k A: {total_cands:,} (avg {total_cands/len(recs_a):.2f}/row, max {max_c})")
    print(f"Blocking recall on sample_key: {hits}/{len(pos)} = {100*hits/len(pos):.2f}%")
    print(f"Missed true pairs ({len(missed)}):")
    for aid, bid in missed[:25]:
        a = id_to_a[aid]
        b = recs_b[id_to_bidx[bid]]
        print(f"  {aid}<->{bid}: A=({a.raw_name!r}, {a.jur}, {a.city_full or a.city_code3}, {a.street_norm!r}, {a.year}, {a.ref})")
        print(f"             B=({b.raw_name!r}, {b.jur}, {b.city_full or b.city_code3}, {b.street_norm!r}, {b.year}, {b.ref})")


if __name__ == "__main__":
    main()
