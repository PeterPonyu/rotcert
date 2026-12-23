#!/usr/bin/env python3
"""Checks of the built RotCert pages (site/public): files, words, addresses, and the numbers against site/data."""

from __future__ import annotations

import hashlib
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public"
STATIC = ROOT / "static"
ALLOWLIST = ROOT / "FIGURE_ALLOWLIST.txt"
DATA = ROOT / "data"

# Other projects, build leftovers and wording that does not belong on the pages.
FORBIDDEN = [
    "BigEarthNet",
    "Matbench",
    "MVTec",
    "isprs",
    "jcp",
    "F1_debt",
    "graphicspath",
    "AutoDL",
    "geospatial-fm",
    "materials-mlip",
    "inspect-gate",
    "asr-gate",
    "Launch →",
    r"\cite",
    r"\ref",
    "certify.g1",
    "certify.g2",
    "/home/",
    "paper_pr.pdf",
    "paper_ieeetran.pdf",
    "TGRS",
    "this paper",
    "manuscript",
    "submission",
    "journal",
    "Elsevier",
    "not accepted",
    "PDF kit",
    "arxiv",
    "companion",
]

ROUTES = [
    "index.html",
    "geometry/index.html",
    "g1/index.html",
    "g2/index.html",
    "evidence/index.html",
    "scenes/index.html",
    "limits/index.html",
    "reproduce/index.html",
    "cite/index.html",
]
FORWARDS = {
    "scenes/index.html": "/rotcert/g1/#readouts",
    "cite/index.html": "/rotcert/reproduce/#cite",
}
LINKS = {
    "index.html": [
        "https://doi.org/10.1016/j.patcog.2026.115454",
        "https://doi.org/10.5281/zenodo.23184005",
        "https://doi.org/10.5281/zenodo.22211671",
    ],
    "reproduce/index.html": [
        "https://doi.org/10.5281/zenodo.23184005",
        "https://doi.org/10.5281/zenodo.22211671",
        "https://doi.org/10.5281/zenodo.21392292",
    ],
}

COMMENT = re.compile(r"<!--.*?-->", re.S)
CODE = re.compile(r"<pre\b.*?</pre>", re.S)
JSON_NAME = re.compile(r"\b[\w.-]+\.jsonl?\b", re.I)
PREFIX = "/rotcert/"
DATA_FILES = [
    "glance.yaml",
    "g1_cells.yaml",
    "g2_cells.yaml",
    "dior_classes.yaml",
    "dota_actionable.yaml",
    "g2_planning.yaml",
]
DATA_DIGEST = "040f33a98d056399"  # change it together with the data


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def page(rel: str) -> str:
    return (PUBLIC / rel).read_text(encoding="utf-8", errors="replace")


def words(markup: str) -> str:
    """Visible text on one line."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", markup)).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def rows(rel: str, table: str) -> list[list[str]]:
    """Cells of the body rows of one table."""
    found = re.search(rf'<table class="?tab {table}\b.*?</table>', page(rel), re.S)
    if not found:
        fail(f"{rel}: table {table} is missing")
    body = found.group(0).split("<tbody>", 1)[1]
    return [
        [words(cell) for cell in re.split(r"<t[hd]\b[^>]*>", row)[1:]]
        for row in re.split(r"<tr\b[^>]*>", body)[1:]
    ]


def records(name: str) -> dict[str, list[dict[str, str]]]:
    """The lists of small records in our data files (a list of flat mappings under each key)."""
    out: dict[str, list[dict[str, str]]] = {}
    current: list[dict[str, str]] | None = None
    for line in (DATA / name).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if not line.startswith(" "):
            key, value = line.split(":", 1)
            current = None if value.strip() else out.setdefault(key, [])
            if value.strip():
                out[key] = [{key: value.strip().strip('"')}]
            continue
        item = line.strip()
        if item.startswith("- "):
            current.append({})
            item = item[2:]
        key, value = item.split(":", 1)
        current[-1][key] = value.strip().strip('"')
    return out


def check_allowlist() -> None:
    listed = {
        line.strip()
        for line in ALLOWLIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    found = {path.relative_to(STATIC).as_posix() for path in STATIC.rglob("*") if path.is_file()}
    if found - listed:
        fail(f"static files not in allowlist: {sorted(found - listed)}")
    if listed - found:
        fail(f"allowlist entries missing on disk: {sorted(listed - found)}")
    print(f"ok: allowlist ({len(found)} static files)")


def check_pdfs() -> None:
    pdfs = list(PUBLIC.rglob("*.pdf"))
    if pdfs:
        fail(f"PDF in public/: {pdfs}")
    print("ok: no PDFs in public/")


def check_leaks() -> None:
    files = list(PUBLIC.rglob("*.html")) + list(PUBLIC.rglob("*.svg"))
    if not files:
        fail("no rendered HTML/SVG")
    for path in files:
        body = COMMENT.sub("", path.read_text(encoding="utf-8", errors="replace"))
        lower = CODE.sub("", body).lower()  # the BibTeX record may name its journal
        for token in FORBIDDEN:
            if token.lower() in lower:
                fail(f"{path}: forbidden {token}")
        if JSON_NAME.search(body):
            fail(f"{path}: json filename in rendered prose")
    print(f"ok: leak scan ({len(files)} files)")


def check_routes_and_prefix() -> None:
    for rel in ROUTES:
        if not (PUBLIC / rel).is_file():
            fail(f"missing route {rel}")
        text = page(rel)
        if re.search(r"""(?:href|src)=["']?/(?:css|js|fonts)/""", text):
            fail(f"{rel}: unprefixed asset root")
        if re.search(r"url\(/fonts/", text):
            fail(f"{rel}: unprefixed font url")
        if re.search(r"href=/(?:[\s>]|$)", text) or 'href="/"' in text:
            fail(f"{rel}: unprefixed home href")
        if "/rotcert/rotcert/" in text:
            fail(f"{rel}: doubled path prefix")
        if PREFIX not in text:
            fail(f"{rel}: missing path prefix")
    for rel, target in FORWARDS.items():
        if f"url={target}" not in page(rel):
            fail(f"{rel}: does not forward to {target}")
    for rel, links in LINKS.items():
        for link in links:
            if link not in page(rel):
                fail(f"{rel}: link {link} is missing")
    print("ok: routes, prefix, forwards, article and archive links")


def same(where: str, shown: str, stored: str) -> None:
    if shown.replace(",", "") != stored:
        fail(f"{where}: the page shows {shown!r}, the data say {stored!r}")


def check_numbers() -> None:
    count = 0
    glance = records("glance.yaml")
    keys = ("dior_g1", "g2_s2anet", "g2_dota", "g2_hrsc")
    for row, key in zip(rows("index.html", "glance"), keys, strict=True):
        same(f"front page, {key}", row[3].replace(" of ", "/"), glance[key][0][key])
        count += 1
    for row, item in zip(rows("evidence/index.html", "cover"), records("g1_cells.yaml")["cells"], strict=True):
        same("coverage", row[0], item["label"])
        same(item["label"], row[2], item["coverage"])
        same(item["label"], row[3], f"{item['lo']} to {item['hi']}")
        count += 3
    for row, item in zip(rows("evidence/index.html", "classes"), records("dior_classes.yaml")["classes"], strict=True):
        for cell, key in ((1, "n_cal"), (2, "orcnn"), (3, "rtmdet")):
            same(item["name"], row[cell], item[key])
        for cell, key in ((4, "g2_orcnn"), (5, "g2_rtmdet")):
            same(item["name"], row[cell], "yes" if item[key] == "certified" else "refused")
        count += 5
    cells = records("g2_cells.yaml")["cells"]
    for row, item in zip(rows("g2/index.html", "recall"), cells, strict=True):
        same(item["label"], row[2], f"{item['certified']} of {item['total']}")
        same(item["label"], row[3], item["finite_floor"])
        same(item["label"], row[4], item["unreachable"])
        count += 3
    choices = re.findall(r"data-n=\"?(\d+)\"? data-at='?(\{.*?\})", page("g2/index.html"))
    for (total, values), item in zip(choices, cells, strict=True):
        stored = [item[key] for key in ("certified", "at_025", "at_030", "at_040")]
        shown = re.findall(r":(\d+)", html.unescape(values))
        if shown != stored or total != item["total"]:
            fail(f"{item['label']}: counts for beta {shown} differ from the data {stored}")
        count += 4
    plan = records("g2_planning.yaml")
    listed = plan["certified"] + plan["finite"] + plan["unreachable"]
    for row, item in zip(rows("g2/index.html", "plan"), listed, strict=True):
        same(item["name"], row[2], item["r_hat"])
        same(item["name"], row[3].removeprefix("needed "), item.get("n_img") or item["floor"])
        wanted = re.findall(r"[\d.]+\d", item["readout"].split(";")[-1])
        if re.findall(r"[\d.]+\d", row[4].replace(",", "")) != wanted:
            fail(f"{item['name']}: the page says {row[4]!r}, the data {item['readout']!r}")
        count += 3
    sheet = re.search(r'<ul class="wrap readouts".*?</ul>', page("g1/index.html"), re.S)
    for entry, item in zip(re.split(r"<li>", sheet.group(0))[1:], records("dota_actionable.yaml")["pilot"], strict=True):
        text = words(entry)
        heading = "any" if item["unconstrained"] == "true" else f"± {item['dtheta']}°"
        for part in (f"centre {item['r_center']} px", f"heading {heading}", f"IoU floor {item['iou_floor']}", f"from {int(item['n_cal']):,} objects"):
            if part not in text:
                fail(f"g1, {item['name']}: {part!r} is missing in {text!r}")
            count += 1
    print(f"ok: {count} numbers on the pages equal the data")


def check_data() -> None:
    digest = hashlib.sha256()
    for name in DATA_FILES:
        path = DATA / name
        if not path.is_file():
            fail(f"missing extract {name}")
        digest.update(path.read_bytes())
    if digest.hexdigest()[:16] != DATA_DIGEST:
        fail(f"site/data changed: digest {digest.hexdigest()[:16]}, expected {DATA_DIGEST}")
    print(f"ok: extract-hash {DATA_DIGEST}")


def main() -> None:
    if not PUBLIC.is_dir():
        fail("site/public missing; run hugo first")
    check_allowlist()
    check_pdfs()
    check_leaks()
    check_routes_and_prefix()
    check_numbers()
    check_data()
    print("all page checks passed")


if __name__ == "__main__":
    main()
