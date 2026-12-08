"""Adversarial unseen-data stress test (completely fresh brands, cities, industries, and noise)."""
from __future__ import annotations

import csv
import ctypes
import ctypes.wintypes as wt
import os
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.matcher import match_registers

# Completely unseen brand roots, modifiers, industries, and cities (zero overlap with register_a/b!)
UNSEEN_PREFIXES = [
    "Valk", "Kest", "Bram", "Thorn", "Casp", "Zeph", "Orch", "Nimb", "Gryph", "Alder",
    "Boreal", "Cobalt", "Drak", "Elan", "Fjord", "Gran", "Halc", "Irid", "Jov", "Krypt",
    "Lumen", "Mirag", "Nectar", "Onyx", "Prism", "Quartz", "Rhodium", "Saff", "Tecton", "Umber",
    "Vertex", "Wren", "Xeno", "Yonder", "Zenon", "Astral", "Brisk", "Cypher", "Dynamo", "Equin",
]
UNSEEN_SUFFIXES = ["ora", "ium", "ex", "is", "on", "ar", "en", "yn", "al", "os", "ix", "an"]
MODIFIERS = ["", "Global", "National", "International", "Overseas", "Allied", "United", "Group", "Brothers", "& Sons", "& Co", "Imports", "Exports"]
INDUSTRIES = ["Robotics", "Semiconductors", "Aerospace", "Biotech", "Solar", "Photonics", "Batteries", "Cloud", "Logistics", "Composites", "Turbines", "Sensors", "Genomics", "Automation", "Catalysts"]
UNSEEN_JUR_CITIES = {
    "AU": ["Sydney", "Melbourne", "Brisbane", "Perth"],
    "CA": ["Toronto", "Vancouver", "Montreal", "Calgary"],
    "CH": ["Zurich", "Geneva", "Basel", "Bern"],
    "KR": ["Seoul", "Busan", "Incheon", "Daegu"],
    "SE": ["Stockholm", "Gothenburg", "Malmo", "Uppsala"],
    "PL": ["Warsaw", "Krakow", "Gdansk", "Wroclaw"],
    "IT": ["Milan", "Turin", "Rome", "Bologna"],
    "ES": ["Madrid", "Barcelona", "Valencia", "Bilbao"],
}
JUR_LEGAL = {
    "AU": [("Pty Ltd", "Pty. Ltd.", "Pty Limited"), ("Ltd", "Limited")],
    "CA": [("Inc", "Inc.", "Incorporated"), ("Corp", "Corp.", "Corporation")],
    "CH": [("AG", "A.G.", "Aktiengesellschaft"), ("GmbH", "G.M.B.H.")],
    "KR": [("Co Ltd", "Co., Ltd.", "Co. Ltd."), ("Inc", "Inc.")],
    "SE": [("AB", "AB"), ("Ltd", "Limited")],
    "PL": [("Sp. z o.o.", "Sp z o o"), ("SA", "S.A.")],
    "IT": [("S.p.A.", "SpA"), ("SRL", "S.R.L.")],
    "ES": [("SA", "S.A."), ("SL", "S.L.")],
}
MOD_ABBR = {"International": ["Intl.", "Intl"], "Brothers": ["Bros.", "Bros"], "Overseas": ["O/S"]}
IND_ABBR = {"Logistics": ["Log."], "Automation": ["Auto."], "Semiconductors": ["Semi."], "Biotech": ["Bio."]}
STREET_TYPES = ["Tech Park", "Innovation Hub", "Harbour Tower", "Science Ave", "Central Plaza"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 5:
        return word
    kind = rng.choice(["swap", "dup", "drop"])
    idx = rng.randint(1, len(word) - 2)
    if kind == "swap":
        return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]
    if kind == "dup":
        return word[:idx] + word[idx] + word[idx:]
    return word[:idx] + word[idx + 1 :]


def _fmt_date(y: int, m: int, d: int, style: int, rng: random.Random) -> str:
    if style == 0:
        return f"{y:04d}-{m:02d}-{d:02d}"
    if style == 1:
        return f"{d:02d}/{m:02d}/{y:04d}"
    if style == 2:
        return f"{m:02d}/{d:02d}/{y:04d}"
    if style == 3:
        return f"{d} {MONTHS[m-1]} {y}"
    if style == 4:
        return f"{y:04d}"
    return rng.choice(["", "-", "N/A", "0000-00-00", "31/02/1990"])


def _render_record(rec_id: str, prefix: str, ent: dict, rng: random.Random, noisy: bool) -> dict:
    brand, mod, ind = ent["brand"], ent["mod"], ent["ind"]
    legal_opts = ent["legal_opts"]
    leg = rng.choice(legal_opts)

    # Apply realistic noise
    if noisy:
        if mod in MOD_ABBR and rng.random() < 0.20:
            mod = rng.choice(MOD_ABBR[mod])
        if ind in IND_ABBR and rng.random() < 0.12:
            ind = rng.choice(IND_ABBR[ind])
        if mod == "& Sons" and rng.random() < 0.5:
            mod = "and Sons"
        if mod == "& Co" and rng.random() < 0.5:
            mod = "and Co"
        if rng.random() < 0.08:
            brand = _typo(brand, rng)
        elif rng.random() < 0.08:
            ind = _typo(ind, rng)

    parts = [p for p in (brand, mod, ind, leg) if p]
    name = " ".join(parts)
    if noisy and rng.random() < 0.12:
        name = name.upper()
    elif noisy and rng.random() < 0.08:
        name = name.lower()
    if noisy and rng.random() < 0.04:
        name = name.replace(" ", "  ", 1)
    if rng.random() < 0.006:
        name = ""

    jur = ent["jur"] if rng.random() > 0.08 else ""
    city = ent["city"]
    if rng.random() < 0.22:
        city = ""
    elif rng.random() < 0.25:
        city = city[:3].upper()
    addr = ent["addr"] if rng.random() > 0.55 else ""
    if city and not addr and rng.random() < 0.005:
        city, addr = addr, city
    elif city and addr and rng.random() < 0.005:
        city, addr = addr, city

    y, m, d = ent["date"]
    inc = _fmt_date(y, m, d, rng.randint(0, 4), rng) if rng.random() > 0.38 else ""
    if not inc and rng.random() < 0.01:
        inc = rng.choice(["0000-00-00", "31/02/1990", "-", "N/A"])
    ref = f"{prefix}{ent['ref']}" if rng.random() < 0.28 else ""
    return {
        "record_id": rec_id,
        "name": name,
        "jurisdiction": jur,
        "city": city,
        "address_line": addr,
        "incorporated": inc,
        "registry_ref": ref,
    }


def generate_unseen_dataset(n_a: int, n_b: int, n_shared: int, seed: int):
    rng = random.Random(seed)
    brands = [p + s for p in UNSEEN_PREFIXES for s in UNSEEN_SUFFIXES]
    jurs = list(UNSEEN_JUR_CITIES.keys())

    def make_entity(idx: int) -> dict:
        jur = rng.choice(jurs)
        city = rng.choice(UNSEEN_JUR_CITIES[jur])
        return {
            "brand": rng.choice(brands),
            "mod": rng.choice(MODIFIERS),
            "ind": rng.choice(INDUSTRIES),
            "legal_opts": rng.choice(JUR_LEGAL[jur]),
            "jur": jur,
            "city": city,
            "addr": f"{rng.randint(1, 450)} {rng.choice(STREET_TYPES)}, {city}",
            "date": (rng.randint(1955, 2025), rng.randint(1, 12), rng.randint(1, 28)),
            "ref": f"{10000000 + idx * 173 + rng.randint(1, 99):08d}",
        }

    shared_entities = [make_entity(i) for i in range(n_shared)]
    only_a_entities = [make_entity(n_shared + i) for i in range(n_a - n_shared)]
    only_b_entities = [make_entity(n_a + i) for i in range(n_b - n_shared)]

    a_rows_meta = []
    for ei, ent in enumerate(shared_entities):
        a_rows_meta.append((ei, ent))
        if rng.random() < 0.02 and len(a_rows_meta) < n_a:
            a_rows_meta.append((ei, ent))
    for ent in only_a_entities:
        if len(a_rows_meta) >= n_a:
            break
        a_rows_meta.append((None, ent))
    a_rows_meta = a_rows_meta[:n_a]
    rng.shuffle(a_rows_meta)

    b_rows_meta = []
    for ei, ent in enumerate(shared_entities):
        b_rows_meta.append((ei, ent))
        if rng.random() < 0.04 and len(b_rows_meta) < n_b:
            b_rows_meta.append((ei, ent))
    for ent in only_b_entities:
        if len(b_rows_meta) >= n_b:
            break
        b_rows_meta.append((None, ent))
    b_rows_meta = b_rows_meta[:n_b]
    rng.shuffle(b_rows_meta)

    a_by_ent: dict[int, list[str]] = {}
    b_by_ent: dict[int, list[str]] = {}
    rows_a = []
    for i, (ei, ent) in enumerate(a_rows_meta):
        rid = f"A{i:06d}"
        rows_a.append(_render_record(rid, "X", ent, rng, noisy=True))
        if ei is not None:
            a_by_ent.setdefault(ei, []).append(rid)

    rows_b = []
    for i, (ei, ent) in enumerate(b_rows_meta):
        rid = f"B{i:06d}"
        # Test 2% company rebrands as well
        ent_b = ent
        if ei is not None and rng.random() < 0.02:
            ent_b = dict(ent)
            ent_b["brand"] = rng.choice(brands)
        rows_b.append(_render_record(rid, "Y", ent_b, rng, noisy=True))
        if ei is not None:
            b_by_ent.setdefault(ei, []).append(rid)

    truth = set()
    for ei, aids in a_by_ent.items():
        for aid in aids:
            for bid in b_by_ent.get(ei, []):
                truth.add((aid, bid))
    return rows_a, rows_b, truth


def run_benchmark(label: str, n_a: int, n_b: int, n_shared: int, seed: int):
    rows_a, rows_b, truth = generate_unseen_dataset(n_a, n_b, n_shared, seed)
    cols = ["record_id", "name", "jurisdiction", "city", "address_line", "incorporated", "registry_ref"]

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        pa, pb, pm = td / "a.csv", td / "b.csv", td / "matches.csv"
        for path, rows in ((pa, rows_a), (pb, rows_b)):
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)

        n_pred, elapsed = match_registers(pa, pb, pm)
        with open(pm, encoding="utf-8") as f:
            preds = {tuple(r) for r in csv.reader(f)}

    tp = len(preds & truth)
    fp = len(preds - truth)
    fn = len(truth - preds)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / len(truth) if truth else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    print(f"[{label}] {n_a:,}x{n_b:,} | time={elapsed:.2f}s | truth={len(truth):,} pred={n_pred:,} | TP={tp:,} FP={fp} FN={fn} | P={p:.4f} R={r:.4f} F1={f1:.4f}")


def main():
    # Pin to 1 CPU core on Windows
    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.SetProcessAffinityMask.argtypes = [wt.HANDLE, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = wt.BOOL
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 1)

    run_benchmark("Unseen 25k x 25k", 25000, 25000, 15000, seed=101)
    run_benchmark("Unseen 50k x 50k", 50000, 50000, 31000, seed=202)


if __name__ == "__main__":
    main()
