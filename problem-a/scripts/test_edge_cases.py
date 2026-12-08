"""Edge-case unit checks for Problem A offline pipeline."""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.matcher import match_registers

COLS = ["record_id", "name", "jurisdiction", "city", "address_line", "incorporated", "registry_ref"]


def run_case(rows_a, rows_b):
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        pa, pb, pm = td / "a.csv", td / "b.csv", td / "matches.csv"
        for p, rs in ((pa, rows_a), (pb, rows_b)):
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=COLS)
                w.writeheader()
                w.writerows(rs)
        match_registers(pa, pb, pm)
        with open(pm, encoding="utf-8") as f:
            return [tuple(r) for r in csv.reader(f)]


def main():
    # 1. Empty inputs -> 0 matches, valid empty output without crashing
    assert run_case([], []) == []

    # 2. Zero matching companies -> 0 matches
    res = run_case(
        [{"record_id": "A000001", "name": "Alpha Robotics Ltd", "jurisdiction": "US", "city": "Boston", "address_line": "", "incorporated": "2020-01-01", "registry_ref": ""}],
        [{"record_id": "B000001", "name": "Omega Fisheries SA", "jurisdiction": "FR", "city": "Paris", "address_line": "", "incorporated": "1999-05-05", "registry_ref": ""}],
    )
    assert res == [], f"Expected [], got {res}"

    # 3. Unicode accents, swapped city/address, ambiguous DMY/MDY dates, CamelCase abbrev, invalid date sentinel
    res = run_case(
        [
            {"record_id": "A000001", "name": "Müller & Söhne Photonics GmbH", "jurisdiction": "DE", "city": "45 Science Park, München", "address_line": "München", "incorporated": "04/09/2015", "registry_ref": ""},
            {"record_id": "A000002", "name": "ZürichIntl. Biotech AG", "jurisdiction": "CH", "city": "Zürich", "address_line": "", "incorporated": "0000-00-00", "registry_ref": "A12345678"},
            {"record_id": "A000003", "name": "São Paulo Solar Ltda.", "jurisdiction": "BR", "city": "SAO", "address_line": "", "incorporated": "31/02/1990", "registry_ref": ""},
        ],
        [
            {"record_id": "B000001", "name": "MULLER AND SOHNE PHOTONICS G.M.B.H.", "jurisdiction": "DE", "city": "MUN", "address_line": "45 Science Park, Munchen", "incorporated": "09/04/2015", "registry_ref": ""},
            {"record_id": "B000002", "name": "Zurich International Biotech Aktiengesellschaft", "jurisdiction": "", "city": "ZUR", "address_line": "", "incorporated": "2010", "registry_ref": "B12345678"},
            {"record_id": "B000003", "name": "Sao Paulo Solar Ltda", "jurisdiction": "BR", "city": "Sao Paulo", "address_line": "", "incorporated": "", "registry_ref": ""},
            {"record_id": "B000004", "name": "Sao Paulo Solar Inc", "jurisdiction": "US", "city": "Boston", "address_line": "", "incorporated": "", "registry_ref": ""},
        ],
    )
    expected = {("A000001", "B000001"), ("A000002", "B000002"), ("A000003", "B000003")}
    assert set(res) == expected, f"Expected {expected}, got {set(res)}"
    print("All edge-case tests passed:", sorted(res))


if __name__ == "__main__":
    main()
