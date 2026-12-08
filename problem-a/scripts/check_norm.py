"""Validate normalize.py against all 1,649 positive pairs in sample_key.csv."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.normalize import normalize_location, normalize_name, normalize_ref, parse_date


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    reg_a = {r["record_id"]: r for r in load_csv(ROOT / "data" / "register_a.csv")}
    reg_b = {r["record_id"]: r for r in load_csv(ROOT / "data" / "register_b.csv")}
    with open(ROOT / "data" / "sample_key.csv", newline="", encoding="utf-8") as f:
        pos = [(r["a_record_id"], r["b_record_id"]) for r in csv.DictReader(f) if r["b_record_id"].strip()]

    exact_core_spaceless = 0
    legal_conflicts = []
    city_conflicts = []
    date_conflicts = []
    year_conflicts = []
    addr_conflicts = []
    ref_conflicts = []
    still_diff_names = []

    for aid, bid in pos:
        a, b = reg_a[aid], reg_b[bid]
        ta, csa, spa, fa, la = normalize_name(a["name"])
        tb, csb, spb, fb, lb = normalize_name(b["name"])
        if spa and spa == spb:
            exact_core_spaceless += 1
        elif spa and spb:
            still_diff_names.append((aid, bid, a["name"], b["name"], csa, csb, la, lb))

        if la and lb and la != lb:
            legal_conflicts.append((aid, bid, la, lb, a["name"], b["name"]))

        cfa, c3a, ada = normalize_location(a["city"], a["address_line"])
        cfb, c3b, adb = normalize_location(b["city"], b["address_line"])
        if cfa and cfb and cfa != cfb:
            city_conflicts.append((aid, bid, cfa, cfb))
        elif c3a and c3b and c3a != c3b:
            city_conflicts.append((aid, bid, c3a, c3b))

        if ada and adb and ada != adb:
            addr_conflicts.append((aid, bid, ada, adb))

        da, ya = parse_date(a["incorporated"])
        db, yb = parse_date(b["incorporated"])
        if da and db and not (da & db):
            date_conflicts.append((aid, bid, a["incorporated"], b["incorporated"], da, db))
        if ya and yb and ya != yb:
            year_conflicts.append((aid, bid, a["incorporated"], b["incorporated"]))

        ra, rb = normalize_ref(a["registry_ref"]), normalize_ref(b["registry_ref"])
        if ra and rb and ra != rb:
            ref_conflicts.append((aid, bid, ra, rb))

    print(f"Total positive pairs: {len(pos)}")
    print(f"Exact core_spaceless match: {exact_core_spaceless} ({100*exact_core_spaceless/len(pos):.1f}%)")
    print(f"Legal canonical conflicts: {len(legal_conflicts)}")
    for x in legal_conflicts[:15]:
        print("  LEGAL:", x)
    print(f"City conflicts: {len(city_conflicts)}")
    for x in city_conflicts[:10]:
        print("  CITY:", x)
    print(f"Address conflicts: {len(addr_conflicts)}")
    for x in addr_conflicts[:10]:
        print("  ADDR:", x)
    print(f"Full-date conflicts: {len(date_conflicts)}")
    for x in date_conflicts[:10]:
        print("  DATE:", x)
    print(f"Year conflicts: {len(year_conflicts)}")
    for x in year_conflicts[:10]:
        print("  YEAR:", x)
    print(f"Ref conflicts: {len(ref_conflicts)}")
    print(f"Non-exact non-empty names: {len(still_diff_names)} (first 30):")
    for x in still_diff_names[:30]:
        print(" ", x)


if __name__ == "__main__":
    main()
