"""Fast, pure-Python pairwise feature computation for entity resolution."""
from __future__ import annotations

import math
from collections import Counter

from .blocking import PreppedRecord

FEATURE_NAMES = [
    "exact_core_spaceless",
    "exact_core_str",
    "idf_cosine",
    "char3_jaccard",
    "core_edit_sim",
    "brand_edit_sim",
    "brand_is_transposition",
    "first_char_match",
    "nonbrand_edit_sim",
    "prefix_match",
    "tok_len_ratio",
    "legal_match",
    "legal_conflict",
    "ref_match",
    "jur_match",
    "city_match",
    "city_conflict",
    "street_match",
    "street_conflict",
    "date_exact",
    "date_conflict",
    "year_match",
    "year_conflict",
    "any_conflict",
    "num_struct_matches",
    "delta_best_core",
]


def _damerau_lev_sim(s1: str, s2: str) -> float:
    """Fast Optimal String Alignment similarity using prefix/suffix trimming."""
    if s1 == s2:
        return 1.0
    l1, l2 = len(s1), len(s2)
    if l1 == 0 or l2 == 0:
        return 0.0
    max_len = l1 if l1 > l2 else l2
    if abs(l1 - l2) > 0.45 * max_len + 1:
        return 1.0 - abs(l1 - l2) / max_len

    # Strip identical prefix and suffix in tight slices (typically shrinks 30-char string to 2-4 chars!)
    start = 0
    min_l = l1 if l1 < l2 else l2
    while start < min_l and s1[start] == s2[start]:
        start += 1
    end1, end2 = l1, l2
    while end1 > start and end2 > start and s1[end1 - 1] == s2[end2 - 1]:
        end1 -= 1
        end2 -= 1

    a = s1[start:end1]
    b = s2[start:end2]
    la, lb = len(a), len(b)
    if la == 0:
        return 1.0 - lb / max_len
    if lb == 0:
        return 1.0 - la / max_len
    if la == 1 and lb == 1:
        return 1.0 - 1.0 / max_len
    if la == 2 and lb == 2 and a[0] == b[1] and a[1] == b[0]:
        return 1.0 - 1.0 / max_len

    if la > lb:
        a, b = b, a
        la, lb = lb, la

    # Quick upper-bound character overlap check before DP when middle slice is sizable
    max_k = int(0.45 * max_len) + 1
    if lb - la > max_k:
        return 1.0 - (lb - la) / max_len
    if la >= 5:
        set_b = set(b)
        shared = sum(1 for ch in a if ch in set_b)
        if lb - shared > max_k:
            return 1.0 - (lb - shared) / max_len

    prev_prev = list(range(la + 1))
    prev = list(range(la + 1))
    curr = [0] * (la + 1)

    for j in range(1, lb + 1):
        curr[0] = j
        c2 = b[j - 1]
        c2_prev = b[j - 2] if j > 1 else ""
        for i in range(1, la + 1):
            c1 = a[i - 1]
            cost = 0 if c1 == c2 else 1
            d = prev[i] + 1
            ins = curr[i - 1] + 1
            sub = prev[i - 1] + cost
            best = d if d < ins else ins
            if sub < best:
                best = sub
            if i > 1 and j > 1 and c1 == c2_prev and a[i - 2] == c2:
                trans = prev_prev[i - 2] + 1
                if trans < best:
                    best = trans
            curr[i] = best
        prev_prev, prev, curr = prev, curr, prev_prev

    return 1.0 - prev[la] / max_len


def build_idf(df_counts: Counter, n_docs: int) -> dict[str, float]:
    """Compute smoothed IDF weights dynamically from the target corpus."""
    idf = {}
    denom = n_docs + 1.0
    for tok, df in df_counts.items():
        idf[tok] = math.log(denom / (df + 1.0)) + 1.0
    return idf


class RecordAux:
    """Precomputed token IDF weights, char 3-gram sets, and non-brand string."""
    __slots__ = ("idf_map", "idf_norm", "nonbrand_str", "char3", "brand_tok")

    def __init__(self, rec: PreppedRecord, idf: dict[str, float], default_idf: float):
        toks = set(rec.core_tokens)
        weights = {t: idf.get(t, default_idf) for t in toks}
        self.idf_map = weights
        self.idf_norm = math.sqrt(sum(w * w for w in weights.values())) if weights else 0.0
        self.brand_tok = rec.rare_tokens[0] if rec.rare_tokens else ""
        self.nonbrand_str = "".join(t for t in rec.core_tokens if t != self.brand_tok)
        sp = rec.core_spaceless
        if len(sp) >= 3:
            self.char3 = frozenset(sp[i : i + 3] for i in range(len(sp) - 2))
        elif sp:
            self.char3 = frozenset((sp,))
        else:
            self.char3 = frozenset()


def build_aux(records: list[PreppedRecord], idf: dict[str, float], n_docs: int) -> list[RecordAux]:
    default_idf = math.log((n_docs + 1.0) / 1.0) + 1.0
    return [RecordAux(r, idf, default_idf) for r in records]


def compute_struct_flags(a: PreppedRecord, b: PreppedRecord):
    """Compute exact structured field match/conflict flags shared across regimes."""
    if a.legal and b.legal:
        legal_match = 1.0 if a.legal == b.legal else 0.0
        legal_conflict = 1.0 - legal_match
    else:
        legal_match = 0.0
        legal_conflict = 0.0

    if a.ref and b.ref:
        ref_match = 1.0 if a.ref == b.ref else 0.0
        ref_conflict = 1.0 - ref_match
    else:
        ref_match = 0.0
        ref_conflict = 0.0

    if a.jur and b.jur:
        jur_match = 1.0 if a.jur == b.jur else 0.0
        jur_conflict = 1.0 - jur_match
    else:
        jur_match = 0.0
        jur_conflict = 0.0

    if a.city_full and b.city_full:
        city_match = 1.0 if a.city_full == b.city_full else 0.0
        city_conflict = 1.0 - city_match
    elif a.city_code3 and b.city_code3:
        city_match = 1.0 if a.city_code3 == b.city_code3 else 0.0
        city_conflict = 1.0 - city_match
    else:
        city_match = 0.0
        city_conflict = 0.0

    if a.street_norm and b.street_norm:
        street_match = 1.0 if a.street_norm == b.street_norm else 0.0
        street_conflict = 1.0 - street_match
    else:
        street_match = 0.0
        street_conflict = 0.0

    if a.dates and b.dates:
        date_exact = 1.0 if (a.dates & b.dates) else 0.0
        date_conflict = 1.0 - date_exact
    else:
        date_exact = 0.0
        date_conflict = 0.0

    if a.year and b.year:
        year_match = 1.0 if a.year == b.year else 0.0
        year_conflict = 1.0 - year_match
    else:
        year_match = 0.0
        year_conflict = 0.0

    nums_conflict = 1.0 if (a.nums and b.nums and a.nums != b.nums and ref_match == 0.0) else 0.0
    romans_conflict = 1.0 if (a.romans and b.romans and a.romans != b.romans and ref_match == 0.0) else 0.0
    any_conflict = max(
        legal_conflict, ref_conflict, jur_conflict,
        city_conflict, street_conflict, date_conflict, year_conflict,
        nums_conflict, romans_conflict,
    )
    return (
        legal_match, legal_conflict,
        ref_match, ref_conflict,
        jur_match, jur_conflict,
        city_match, city_conflict,
        street_match, street_conflict,
        date_exact, date_conflict,
        year_match, year_conflict,
        any_conflict,
    )


def is_structural_match(flags, ref_unique: bool = True, street_unique: bool = True) -> bool:
    """High-precision Regime 1 rule for renamed or missing-name records."""
    (
        _lm, _lc,
        ref_match, _rc,
        _jm, _jc,
        _cm, _cc,
        street_match, _sc,
        date_exact, _dc,
        year_match, _yc,
        any_conflict,
    ) = flags
    if any_conflict > 0.0:
        return False
    if ref_match > 0.0 and ref_unique:
        return True
    if street_match > 0.0 and street_unique and (date_exact > 0.0 or year_match > 0.0):
        return True
    return False


def compute_name_features(
    a: PreppedRecord,
    b: PreppedRecord,
    aa: RecordAux,
    ba: RecordAux,
    flags,
) -> list[float]:
    """Compute feature vector for pairs where both records have a company name."""
    (
        legal_match, legal_conflict,
        ref_match, _rc,
        jur_match, _jc,
        city_match, city_conflict,
        street_match, street_conflict,
        date_exact, date_conflict,
        year_match, year_conflict,
        any_conflict,
    ) = flags

    exact_core_spaceless = 1.0 if a.core_spaceless == b.core_spaceless else 0.0
    exact_core_str = 1.0 if a.core_str == b.core_str else 0.0

    if exact_core_spaceless:
        idf_cosine = 1.0
        char3_jaccard = 1.0
        core_edit_sim = 1.0
        brand_exact = 1.0 if (aa.brand_tok and aa.brand_tok == ba.brand_tok) else 0.0
        brand_edit_sim = 1.0
        brand_is_transposition = 0.0
        first_char_match = 1.0
        nonbrand_edit_sim = 1.0
        prefix_match = 1.0
        tok_len_ratio = 1.0
    else:
        if aa.idf_norm > 0.0 and ba.idf_norm > 0.0:
            common = aa.idf_map.keys() & ba.idf_map.keys()
            dot = sum(aa.idf_map[t] * ba.idf_map[t] for t in common)
            idf_cosine = dot / (aa.idf_norm * ba.idf_norm)
        else:
            idf_cosine = 0.0

        c3a, c3b = aa.char3, ba.char3
        if c3a and c3b:
            inter = len(c3a & c3b)
            char3_jaccard = inter / (len(c3a) + len(c3b) - inter)
        else:
            char3_jaccard = 0.0

        first_char_match = 1.0 if a.core_spaceless[0] == b.core_spaceless[0] else 0.0
        brand_exact = 1.0 if (aa.brand_tok and aa.brand_tok == ba.brand_tok) else 0.0

        brand_is_transposition = 0.0
        bt_a, bt_b = aa.brand_tok, ba.brand_tok
        if brand_exact:
            brand_edit_sim = 1.0
        elif bt_a and bt_b and abs(len(bt_a) - len(bt_b)) <= 2 and (bt_a[0] == bt_b[0] or char3_jaccard >= 0.35):
            s_max = _damerau_lev_sim(bt_a, bt_b)
            if a.core_tokens and b.core_tokens and (a.core_tokens[0] != bt_a or b.core_tokens[0] != bt_b):
                s_lead = _damerau_lev_sim(a.core_tokens[0], b.core_tokens[0])
                if s_lead > s_max:
                    s_max = s_lead
            brand_edit_sim = s_max
            if (
                len(bt_a) >= 4
                and len(bt_a) == len(bt_b)
                and sorted(bt_a) == sorted(bt_b)
                and s_max >= 0.75
            ):
                brand_is_transposition = 1.0
        else:
            brand_edit_sim = 0.0

        sa, sb = a.core_spaceless, b.core_spaceless
        shorter, longer = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
        prefix_match = 1.0 if (len(shorter) >= 6 and longer.startswith(shorter)) else 0.0

        if char3_jaccard >= 0.32 or prefix_match == 1.0 or (len(sa) <= 12 and len(sb) <= 12 and first_char_match):
            core_edit_sim = _damerau_lev_sim(sa, sb)
        else:
            core_edit_sim = char3_jaccard

        if aa.nonbrand_str and ba.nonbrand_str:
            if aa.nonbrand_str == ba.nonbrand_str:
                nonbrand_edit_sim = 1.0
            elif char3_jaccard >= 0.32:
                nonbrand_edit_sim = _damerau_lev_sim(aa.nonbrand_str, ba.nonbrand_str)
            else:
                nonbrand_edit_sim = 0.0
        elif not aa.nonbrand_str and not ba.nonbrand_str:
            nonbrand_edit_sim = 1.0
        else:
            nonbrand_edit_sim = 0.0

        la_t, lb_t = len(a.core_tokens), len(b.core_tokens)
        tok_len_ratio = min(la_t, lb_t) / max(la_t, lb_t) if max(la_t, lb_t) > 0 else 0.0

    num_struct = jur_match + city_match + street_match + date_exact + year_match + legal_match + ref_match

    return [
        exact_core_spaceless,
        exact_core_str,
        idf_cosine,
        char3_jaccard,
        core_edit_sim,
        brand_edit_sim,
        brand_is_transposition,
        first_char_match,
        nonbrand_edit_sim,
        prefix_match,
        tok_len_ratio,
        legal_match,
        legal_conflict,
        ref_match,
        jur_match,
        city_match,
        city_conflict,
        street_match,
        street_conflict,
        date_exact,
        date_conflict,
        year_match,
        year_conflict,
        any_conflict,
        num_struct,
        0.0,
    ]


def add_query_relative_features(rows_feats: list[list[float]]) -> None:
    """Populate delta_best_core across all candidates of one A-record."""
    if not rows_feats:
        return
    # Indices: core_edit_sim=4, any_conflict=23, delta_best_core=25
    no_conf = [r for r in rows_feats if r[23] == 0.0]
    pool = no_conf if no_conf else rows_feats
    best_core = max(r[4] for r in pool)
    for r in rows_feats:
        r[25] = best_core - r[4]
