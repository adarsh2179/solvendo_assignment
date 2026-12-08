"""Reproducible live verifier for Problem B primary sources, documents, and cited URLs."""
import html as html_lib
import io
import json
import re
import ssl
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    import PyPDF2
    PdfReader = PyPDF2.PdfReader

CTX = ssl.create_default_context()
HEADERS = {"User-Agent": "Mozilla/5.0"}
BASE_DIR = Path(__file__).resolve().parent.parent


def fetch(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return r.read()


def fetch_text(url: str, timeout: int = 45) -> str:
    return fetch(url, timeout=timeout).decode("utf-8", errors="replace")


def clean_html(html: str) -> str:
    txt = html_lib.unescape(html)
    txt = html_lib.unescape(txt)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", txt)).strip()


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_tr = False
        self.in_td = False
        self.rows = []
        self.cur_row = []
        self.cur_cell = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t == "tr":
            self.in_tr = True
            self.cur_row = []
        elif t in ("td", "th") and self.in_tr:
            self.in_td = True
            self.cur_cell = []

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("td", "th") and self.in_td:
            self.in_td = False
            self.cur_row.append(re.sub(r"\s+", " ", "".join(self.cur_cell)).strip())
        elif t == "tr" and self.in_tr:
            self.in_tr = False
            if self.cur_row:
                self.rows.append(self.cur_row)

    def handle_data(self, data):
        if self.in_td:
            self.cur_cell.append(data)


def check_url_status(url: str) -> int:
    req = urllib.request.Request(url, headers=HEADERS, method="GET")
    with urllib.request.urlopen(req, timeout=25, context=CTX) as r:
        return r.status


def main() -> int:
    # 1. Verify all cited http/https URLs in answers.json resolve cleanly (HTTP 200)
    answers = json.loads((BASE_DIR / "answers.json").read_text(encoding="utf-8"))
    urls = sorted({u.rstrip(".,;") for a in answers for u in re.findall(r"https?://[^\s\]]+", a["primary_source"])})
    print(f"=== URL HEALTH CHECK ({len(urls)} unique URLs) ===")
    for u in urls:
        try:
            code = check_url_status(u)
            print(f"  HTTP {code}: {u}")
        except Exception as e:
            print(f"  ERR ({e}): {u}")
            return 1

    # 2. Verify NATO assertions
    nato_txt = clean_html(fetch_text("https://www.nato.int/en/about-us/organization/nato-member-countries"))
    assert "Twelve countries from Europe and North America signed the North Atlantic Treaty on 4 April 1949" in nato_txt
    assert "Montenegro became a member of the Alliance on 5 June 2017" in nato_txt
    assert "27 March 2020, it became NATO's 30th member" in nato_txt
    assert "4 April 2023, becoming NATO's 31st member" in nato_txt
    assert "7 March 2024, becoming NATO's 32nd member" in nato_txt
    print("NATO assertions: PASS")

    # 3. Verify WTO assertions
    wto_js = fetch_text("https://www.wto.org/library/countrylib.js")
    assert "var numMembers = 166;" in wto_js
    assert 'var lastMemberDate = "30/08/2024";' in wto_js
    comoros_txt = clean_html(fetch_text("https://www.wto.org/english/thewto_e/acc_e/a1_comoros_e.htm"))
    timor_txt = clean_html(fetch_text("https://www.wto.org/english/thewto_e/acc_e/a1_timor_leste_e.htm"))
    assert "Comoros became the 165th WTO member on 21 August 2024." in comoros_txt
    assert "Timor-Leste became the 166th WTO member on 30 August 2024." in timor_txt
    print("WTO assertions: PASS")

    # 4. Verify UNTC depositary headers, rows & footnotes
    bbnj_html = fetch_text("https://treaties.un.org/Pages/ViewDetails.aspx?src=TREATY&mtdsg_no=XXI-10&chapter=21&clang=_en")
    bbnj_txt = clean_html(bbnj_html)
    assert "Signatories : 145." in bbnj_txt
    assert "Entry into force : 17 January 2026" in bbnj_txt

    rome_html = fetch_text("https://treaties.un.org/Pages/ViewDetails.aspx?src=TREATY&mtdsg_no=XVIII-10&chapter=18&clang=_en")
    rome_txt = clean_html(rome_html)
    assert "Signatories : 137." in rome_txt and "Parties : 125" in rome_txt
    assert "Entry into force : 1 July 2002, in accordance with article 126" in rome_txt
    assert "29 May 2026, the Government of Hungary notified the Secretary-General" in rome_txt
    assert "6 May 2002, the Government of the United States of America informed" in rome_txt
    assert "30 November 2016, the Government of the Russian Federation informed" in rome_txt

    att_html = fetch_text("https://treaties.un.org/Pages/ViewDetails.aspx?src=TREATY&mtdsg_no=XXVI-8&chapter=26&clang=_en")
    att_txt = clean_html(att_html)
    assert "Signatories : 130." in att_txt and "Parties : 118" in att_txt
    assert "Entry into force : 24 December 2014, in accordance with article 22" in att_txt
    assert "18 July 2019, the Government of the United States of America informed" in att_txt

    tpnw_html = fetch_text("https://treaties.un.org/Pages/ViewDetails.aspx?src=TREATY&mtdsg_no=XXVI-9&chapter=26&clang=_en")
    tpnw_txt = clean_html(tpnw_html)
    assert "Signatories : 96." in tpnw_txt and "Parties : 75" in tpnw_txt
    assert "Entry into force : 22 January 2021, in accordance with article 15" in tpnw_txt
    tp = TableParser()
    tp.feed(tpnw_html)
    tonga_rows = [r[:3] for r in tp.rows if r and r[0].startswith("Tonga")]
    assert tonga_rows == [["Tonga", "", "7 Jul 2026 a"]], f"Unexpected Tonga row: {tonga_rows}"

    paris_txt = clean_html(fetch_text("https://treaties.un.org/Pages/ViewDetails.aspx?src=TREATY&mtdsg_no=XXVII-7-d&chapter=27&clang=_en"))
    assert "Entry into force : 4 November 2016" in paris_txt
    assert "took effect on 4 November 2020" in paris_txt
    assert "took effect on 27 January 2026" in paris_txt
    print("UNTC assertions: PASS")

    # 5. Verify BBNJ Art 68(1) & Rome Statute Art 126 PDFs
    bbnj_r = PdfReader(io.BytesIO(fetch("https://documents.un.org/api/symbol/access?s=A/CONF.232/2023/4&l=en&t=pdf", timeout=60)))
    assert "120 days after the date of deposit of the sixtieth instrument" in clean_html(bbnj_r.pages[45].extract_text() or "")
    rs_r = PdfReader(io.BytesIO(fetch("https://www.icc-cpi.int/sites/default/files/RS-Eng.pdf", timeout=60)))
    assert "first day of the month after the 60th day following the date of the deposit of the 60th instrument" in clean_html(rs_r.pages[87].extract_text() or "")
    print("Treaty PDF assertions: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
