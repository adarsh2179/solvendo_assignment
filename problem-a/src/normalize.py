"""Generalizable normalization utilities for company records."""
import re
import unicodedata

# Multi-word and single-word legal entity forms mapped to canonical classes.
# Checked longest-first at the end of a cleaned company name.
LEGAL_SUFFIX_RULES = [
    ("private limited", "pvt_ltd"),
    ("prvate limited", "pvt_ltd"),
    ("private ltd", "pvt_ltd"),
    ("pvt limited", "pvt_ltd"),
    ("pvt ltd", "pvt_ltd"),
    ("p ltd", "pvt_ltd"),
    ("pte limited", "pte_ltd"),
    ("pte ltd", "pte_ltd"),
    ("pet ltd", "pte_ltd"),
    ("pte l", "pte_ltd"),
    ("kabushiki kaisha", "kk"),
    ("kabushik kaisha", "kk"),
    ("k k", "kk"),
    ("kk", "kk"),
    ("aktiengesellschaft", "ag"),
    ("a g", "ag"),
    ("ag", "ag"),
    ("g m b h", "gmbh"),
    ("gmb h", "gmbh"),
    ("gmbh", "gmbh"),
    ("s a r l", "sarl"),
    ("sarl", "sarl"),
    ("co ltd", "co_ltd"),
    ("co limited", "co_ltd"),
    ("pty ltd", "pty_ltd"),
    ("pty limited", "pty_ltd"),
    ("sdn bhd", "sdn_bhd"),
    ("s p a", "spa"),
    ("s r l", "srl"),
    ("srl", "srl"),
    ("sp z o o", "sp_zoo"),
    ("gmbh and co kg", "gmbh_kg"),
    ("p l c", "plc"),
    ("plc", "plc"),
    ("l l c", "llc"),
    ("llc", "llc"),
    ("l lc", "llc"),
    ("b v", "bv"),
    ("bv", "bv"),
    ("n v", "nv"),
    ("nv", "nv"),
    ("f z e", "fze"),
    ("fze", "fze"),
    ("ltda", "ltda"),
    ("s a", "sa"),
    ("sa", "sa"),
    ("incorporated", "inc"),
    ("incorrporated", "inc"),
    ("inc", "inc"),
    ("corporation", "corp"),
    ("corp", "corp"),
    ("limited", "ltd"),
    ("ltd", "ltd"),
    ("td", "ltd"),
    ("lcl", "llc"),
]

# O(1) trailing token lookup for legal suffixes (replaces 45 sequential regex scans)
_LEGAL_MAP = {pat: canon for pat, canon in LEGAL_SUFFIX_RULES}
_MAX_LEGAL_TOKENS = max(len(pat.split()) for pat in _LEGAL_MAP)

# Long legal suffixes that can safely be detected even if a space shifted across the boundary
# (e.g., "HoldingsI ncorporated", "FinancePte Ltd")
_SPACELESS_LEGAL = [
    ("privatelimited", "pvt_ltd"),
    ("pvtlimited", "pvt_ltd"),
    ("privateltd", "pvt_ltd"),
    ("ptelimited", "pte_ltd"),
    ("pteltd", "pte_ltd"),
    ("kabushikikaisha", "kk"),
    ("kabushikkaisha", "kk"),
    ("aktiengesellschaft", "ag"),
    ("incorporated", "inc"),
    ("corporation", "corp"),
]

# Common business word & modifier canonicalization (applied before legal/core split)
ABBREV_MAP = {
    "intl": "international",
    "itl": "international",
    "int": "international",
    "bros": "brothers",
    "bors": "brothers",
    "inds": "industries",
    "ind": "industries",
    "ent": "enterprises",
    "engg": "engineering",
    "eng": "engineering",
    "elec": "electronics",
    "chem": "chemicals",
    "cheem": "chemicals",
    "pharma": "pharmaceuticals",
    "phrama": "pharmaceuticals",
    "infra": "infrastructure",
    "tech": "technologies",
    "mfg": "manufacturing",
    "sys": "systems",
    "svcs": "services",
    "mgmt": "management",
    "corp": "corporation",
    "inc": "incorporated",
    "pvt": "private",
    "nds": "industries",
}

MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_DATE_ISO = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_DATE_SLASH = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_DATE_TEXT = re.compile(r"^(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})$")
_DATE_YEAR = re.compile(r"^(\d{4})$")
_HAS_DIGIT = re.compile(r"\d")


def fold_ascii(s: str) -> str:
    """Fold Unicode accents to plain ASCII and lowercase."""
    if not s:
        return ""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()


def clean_alnum(s: str) -> str:
    """Normalize punctuation, '&' -> 'and', 'o/s' -> 'overseas', collapse whitespace."""
    s = fold_ascii(s)
    if not s:
        return ""
    s = s.replace("&", " and ")
    s = re.sub(r"\bo/s\b", " overseas ", s)
    # Collapse single-letter dotted acronyms like P.L.C. or G.M.B.H. or B.V.
    # Replace dots/commas/slashes/hyphens with spaces
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def normalize_name(raw_name: str):
    """Return (core_tokens, core_str, core_spaceless, full_norm, legal_canon)."""
    # Split CamelCase joins like "PelunaIntl." or "FinancePte" before lowercasing
    raw_split = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw_name or "")
    cleaned = clean_alnum(raw_split)
    if not cleaned:
        return (), "", "", "", ""

    tokens = cleaned.split()
    nospace = "".join(tokens)
    legal = ""
    core_tokens = tokens

    # O(1) longest-first trailing token dictionary lookup
    max_k = min(_MAX_LEGAL_TOKENS, len(tokens))
    for k in range(max_k, 0, -1):
        cand = " ".join(tokens[-k:])
        canon = _LEGAL_MAP.get(cand)
        if canon is not None:
            legal = canon
            core_tokens = tokens[:-k]
            break

    for s_pat, canon in _SPACELESS_LEGAL:
        if nospace.endswith(s_pat) and len(nospace) > len(s_pat):
            # Upgrade if no legal matched yet, OR if a shorter suffix like "ltd" hid "pteltd"/"pvtltd"
            if not legal or (canon != legal and len(s_pat) > len(legal) + 2):
                legal = canon
                core_nospace = nospace[: -len(s_pat)]
                acc = 0
                rebuilt = []
                for tok in tokens:
                    if acc >= len(core_nospace):
                        break
                    take = min(len(tok), len(core_nospace) - acc)
                    rebuilt.append(tok[:take])
                    acc += take
                core_tokens = rebuilt
            break

    expanded = [ABBREV_MAP.get(t, t) for t in core_tokens]
    core_str = " ".join(expanded)
    core_spaceless = "".join(expanded)

    full_tokens = [ABBREV_MAP.get(t, t) for t in tokens]
    full_norm = " ".join(full_tokens)
    return tuple(expanded), core_str, core_spaceless, full_norm, legal


_DAYS_IN_MONTH = (0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _valid_ymd(y: int, m: int, d: int) -> bool:
    if not (1700 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= _DAYS_IN_MONTH[m]):
        return False
    if m == 2 and d == 29:
        return (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    return True


def parse_date(raw_date: str):
    """Return (frozenset_of_(y,m,d)_tuples, year_or_None).

    Supports ambiguous DD/MM/YYYY vs MM/DD/YYYY and rejects impossible calendar
    dates (e.g. 0000-00-00, 31/02/1990) as missing.
    """
    s = raw_date.strip()
    if not s or s in {"-", "N/A", "NA", "null", "NULL", "None"}:
        return frozenset(), None

    m = _DATE_ISO.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid_ymd(y, mo, d):
            return frozenset({(y, mo, d)}), y
        return frozenset(), None

    m = _DATE_SLASH.match(s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        opts = set()
        if _valid_ymd(y, b, a):
            opts.add((y, b, a))
        if _valid_ymd(y, a, b):
            opts.add((y, a, b))
        if opts:
            return frozenset(opts), y
        return frozenset(), None

    m = _DATE_TEXT.match(s)
    if m:
        d, mon_str, y = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        mo = MONTHS.get(mon_str)
        if mo and _valid_ymd(y, mo, d):
            return frozenset({(y, mo, d)}), y
        return frozenset(), None

    m = _DATE_YEAR.match(s)
    if m:
        y = int(m.group(1))
        if 1700 <= y <= 2100:
            return frozenset(), y
        return frozenset(), None

    # Fallback: extract 4-digit year if present
    ym = re.search(r"\b(19\d{2}|20\d{2})\b", s)
    if ym:
        return frozenset(), int(ym.group(1))
    return frozenset(), None


def normalize_location(raw_city: str, raw_addr: str):
    """Extract (city_full, city_code3, addr_norm) handling swapped city/address_line."""
    c = raw_city.strip()
    a = raw_addr.strip()

    c_has_digit = bool(_HAS_DIGIT.search(c))
    a_has_digit = bool(_HAS_DIGIT.search(a))

    if c_has_digit and not a_has_digit:
        addr_raw = c
        city_raw = a
    elif not c and a and not a_has_digit and "," not in a:
        # Swapped city stored in address_line while city was blank
        city_raw = a
        addr_raw = ""
    else:
        city_raw = c
        addr_raw = a

    # If city is still empty but address_line has ", <City>" at the end, extract city hint
    city_norm = clean_alnum(city_raw)
    addr_norm = clean_alnum(addr_raw)
    if not city_norm and "," in addr_raw:
        tail = clean_alnum(addr_raw.split(",")[-1])
        if tail and not _HAS_DIGIT.search(tail):
            city_norm = tail

    city_code3 = ""
    city_full = ""
    if city_norm:
        if len(city_norm) <= 4 and " " not in city_norm:
            city_code3 = city_norm[:3]
        else:
            city_full = city_norm
            city_code3 = city_norm[:3]

    # Only keep addr_norm as street address if it looks like a street address (has digits)
    # or is distinct from city_norm
    street_norm = addr_norm if (addr_norm and addr_norm != city_norm and (_HAS_DIGIT.search(addr_norm) or "," in addr_raw)) else ""
    return city_full, city_code3, street_norm


def normalize_ref(raw_ref: str) -> str:
    """Strip leading file prefix letter (A/B) and keep alphanumeric core if present."""
    s = raw_ref.strip().upper()
    if not s:
        return ""
    if len(s) > 1 and s[0].isalpha() and s[1:].isdigit():
        return s[1:]
    # General fallback: strip leading non-digit prefix if digits exist
    digits = re.sub(r"\D", "", s)
    return digits if len(digits) >= 4 else s
