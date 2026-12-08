"""Fast, generalizable multi-key blocking for company record linkage."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .normalize import (
    normalize_location,
    normalize_name,
    normalize_ref,
    parse_date,
)

_NUM_RE = re.compile(r"\d+")
_ROMAN_TOKENS = frozenset({"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"})


@dataclass
class PreppedRecord:
    idx: int
    record_id: str
    raw_name: str
    core_tokens: tuple
    core_str: str
    core_spaceless: str
    full_norm: str
    legal: str
    jur: str
    city_full: str
    city_code3: str
    street_norm: str
    dates: frozenset
    year: int | None
    ref: str
    rare_tokens: tuple
    nums: tuple = ()
    romans: tuple = ()


def prepare_records(rows: list[dict], df_counts: Counter | None = None):
    """Normalize all rows into PreppedRecord instances and compute token DF."""
    prelim = []
    if df_counts is None:
        df_counts = Counter()
        compute_df = True
    else:
        compute_df = False

    for idx, r in enumerate(rows):
        core_tokens, core_str, core_spaceless, full_norm, legal = normalize_name(r.get("name") or "")
        jur = (r.get("jurisdiction") or "").strip().upper()
        city_full, city_code3, street_norm = normalize_location(r.get("city") or "", r.get("address_line") or "")
        dates, year = parse_date(r.get("incorporated") or "")
        ref = normalize_ref(r.get("registry_ref") or "")
        if compute_df:
            for t in set(core_tokens):
                df_counts[t] += 1
        prelim.append((
            idx, (r.get("record_id") or "").strip(), r.get("name") or "",
            core_tokens, core_str, core_spaceless, full_norm, legal,
            jur, city_full, city_code3, street_norm, dates, year, ref
        ))

    records = []
    for item in prelim:
        core_tokens = item[3]
        core_str = item[4]
        # Order tokens by lowest document frequency (rarest brand tokens first)
        rare = tuple(sorted(set(core_tokens), key=lambda t: (df_counts.get(t, 1), -len(t))))
        nums = tuple(_NUM_RE.findall(core_str)) if core_str else ()
        romans = tuple(t for t in core_tokens if t in _ROMAN_TOKENS)
        records.append(PreppedRecord(*item, rare_tokens=rare, nums=nums, romans=romans))
    return records, df_counts


def _del1_sigs(tok: str) -> set[str]:
    """Generate 1-character deletion signatures (plus sorted-chars for transpositions)."""
    sigs = {tok}
    if 4 <= len(tok) <= 14:
        for i in range(len(tok)):
            sigs.add(tok[:i] + tok[i + 1 :])
        sigs.add("s:" + "".join(sorted(tok)))
    return sigs


class CandidateBlocker:
    """Multi-key inverted index over B records with jurisdiction-aware pruning."""

    def __init__(self, recs_b: list[PreppedRecord], df_b: Counter):
        self.recs_b = recs_b
        self.n_b = len(recs_b)
        self.df_b = df_b

        # Structural indices (exact across whole B)
        self.by_ref = defaultdict(list)
        self.by_street = defaultdict(list)
        self.by_jur_date = defaultdict(list)
        self.by_city3_date = defaultdict(list)

        # Name indices partitioned by jurisdiction + wildcard all-jur index
        self.by_exact_spaceless = defaultdict(list)
        self.by_exact_spaceless_all = defaultdict(list)
        self.by_tok_jur = defaultdict(list)
        self.by_tok_all = defaultdict(list)
        self.by_sig_jur = defaultdict(list)
        self.by_sig_all = defaultdict(list)

        # Dynamic DF threshold: skip super-generic words like "national", "industries"
        # Brand words appear ~0.25-0.4% of corpus; industry/modifier words appear >2%.
        max_tok_df = max(120, int(0.008 * self.n_b))
        # Allow slightly larger brand clusters in typo signatures for concentrated registries
        max_sig_df = max(250, int(0.015 * self.n_b))
        # Cap degenerate structural buckets (e.g., registered agents or Jan-1 placeholder dates)
        self.max_ref_bucket = 8
        self.max_street_bucket = max(15, int(0.0005 * self.n_b))
        self.max_date_bucket = max(40, int(0.002 * self.n_b))

        for b in recs_b:
            bi = b.idx
            bj = b.jur
            if b.ref:
                self.by_ref[b.ref].append(bi)
            if b.street_norm:
                self.by_street[b.street_norm].append(bi)
            if b.dates:
                if bj:
                    for d in b.dates:
                        self.by_jur_date[(bj, d)].append(bi)
                if b.city_code3:
                    for d in b.dates:
                        self.by_city3_date[(b.city_code3, d)].append(bi)

            if b.core_spaceless:
                self.by_exact_spaceless[(b.core_spaceless, bj)].append(bi)
                self.by_exact_spaceless_all[b.core_spaceless].append(bi)

            # Index up to 2 rarest distinctive tokens per record (supports 2-char acronyms like GE, 3M)
            indexed_rare = 0
            for t in b.rare_tokens:
                if len(t) >= 2 and df_b.get(t, 0) <= max_tok_df:
                    self.by_tok_jur[(t, bj)].append(bi)
                    self.by_tok_all[t].append(bi)
                    indexed_rare += 1
                    if indexed_rare >= 2:
                        break
            # Fallback if all tokens were frequent (e.g. "National Foods"): index rarest 1 anyway
            if indexed_rare == 0 and b.rare_tokens:
                t0 = b.rare_tokens[0]
                if len(t0) >= 2:
                    self.by_tok_jur[(t0, bj)].append(bi)
                    self.by_tok_all[t0].append(bi)

            # Typo-tolerant 1-delete / anagram signature on the single rarest token (and first token)
            sig_tokens = []
            if b.rare_tokens:
                sig_tokens.append(b.rare_tokens[0])
            if b.core_tokens and b.core_tokens[0] not in sig_tokens:
                sig_tokens.append(b.core_tokens[0])
            for st in sig_tokens:
                if len(st) >= 4 and df_b.get(st, 0) <= max_sig_df:
                    for sig in _del1_sigs(st):
                        self.by_sig_jur[(sig, bj)].append(bi)
                        self.by_sig_all[sig].append(bi)

    def candidates_for(self, a: PreppedRecord, max_bucket: int | None = None) -> set[int]:
        """Retrieve deduplicated candidate B indices for a single A record."""
        if max_bucket is None:
            max_bucket = max(800, int(0.016 * self.n_b))
        cands = set()
        aj = a.jur

        if a.ref:
            b_ref = self.by_ref.get(a.ref)
            if b_ref and len(b_ref) <= self.max_ref_bucket:
                cands.update(b_ref)
        if a.street_norm:
            b_st = self.by_street.get(a.street_norm)
            if b_st and len(b_st) <= self.max_street_bucket:
                cands.update(b_st)
        if a.dates:
            if aj:
                for d in a.dates:
                    b_jd = self.by_jur_date.get((aj, d))
                    if b_jd and len(b_jd) <= self.max_date_bucket:
                        cands.update(b_jd)
            if a.city_code3:
                for d in a.dates:
                    b_cd = self.by_city3_date.get((a.city_code3, d))
                    if b_cd and len(b_cd) <= self.max_date_bucket:
                        cands.update(b_cd)

        def add_jur_bucket(idx_jur, idx_all, key):
            if aj:
                b1 = idx_jur.get((key, aj))
                if b1 and len(b1) <= max_bucket:
                    cands.update(b1)
                b2 = idx_jur.get((key, ""))
                if b2 and len(b2) <= max_bucket:
                    cands.update(b2)
            else:
                b_all = idx_all.get(key)
                if b_all and len(b_all) <= max_bucket:
                    cands.update(b_all)

        if a.core_spaceless:
            add_jur_bucket(self.by_exact_spaceless, self.by_exact_spaceless_all, a.core_spaceless)

        for t in a.rare_tokens[:2]:
            if len(t) >= 2:
                add_jur_bucket(self.by_tok_jur, self.by_tok_all, t)

        sig_tokens = []
        if a.rare_tokens:
            sig_tokens.append(a.rare_tokens[0])
        if a.core_tokens and a.core_tokens[0] not in sig_tokens:
            sig_tokens.append(a.core_tokens[0])
        for st in sig_tokens:
            if len(st) >= 4:
                for sig in _del1_sigs(st):
                    add_jur_bucket(self.by_sig_jur, self.by_sig_all, sig)

        # Fast O(1) conflict pruning inside blocking (0 observed true conflicts).
        # Exempt exact registry_ref or exact normalized core name in case of rare field typos.
        if not cands:
            return cands
        pruned = set()
        recs_b = self.recs_b
        a_ref = a.ref
        a_sp = a.core_spaceless
        a_legal = a.legal
        a_year = a.year
        a_dates = a.dates
        a_cf = a.city_full
        a_c3 = a.city_code3
        a_nums = a.nums
        a_romans = a.romans
        for bi in cands:
            b = recs_b[bi]
            if aj and b.jur and aj != b.jur:
                continue
            if a_ref and b.ref and a_ref != b.ref:
                continue
            ref_exact = bool(a_ref and b.ref and a_ref == b.ref)
            if a_legal and b.legal and a_legal != b.legal and not ref_exact:
                continue
            if not ref_exact:
                if a_nums and b.nums and a_nums != b.nums:
                    continue
                if a_romans and b.romans and a_romans != b.romans:
                    continue
            exact_key = ref_exact or (a_sp and b.core_spaceless and a_sp == b.core_spaceless)
            if not exact_key:
                if a_year and b.year and a_year != b.year:
                    continue
                if a_dates and b.dates and not (a_dates & b.dates):
                    continue
                if a_cf and b.city_full and a_cf != b.city_full:
                    continue
                elif a_c3 and b.city_code3 and a_c3 != b.city_code3:
                    continue
            pruned.add(bi)
        return pruned
