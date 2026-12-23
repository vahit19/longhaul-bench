"""Stage 3b integrity pass: resolve every reference of the submission bibliography.

For each entry with a DOI the record is fetched from Crossref (and from DataCite for DOIs
Crossref does not hold, such as Zenodo deposits) and the stored title, year and container are
compared with the publisher record. Entries without a DOI are listed so they can be checked by
hand. Nothing is rewritten here; the script only reports.

Usage:
    python scripts/check_refs.py paper/neuro/refs_submission.bib
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = "reference-check/1.0 (academic reference verification; mailto:noreply@example.org)"


def entries(text: str) -> list[dict]:
    out = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,]+),", text):
        start = m.end()
        depth, i = 1, text.index("{", m.start())
        i += 1
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[start:i]
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*[{\"]", body):
            key = fm.group(1).lower()
            j, d = fm.end(), 1
            while j < len(body) and d:
                if body[j] == "{":
                    d += 1
                elif body[j] == "}":
                    d -= 1
                j += 1
            fields[key] = re.sub(r"[{}]", "", body[fm.end():j - 1]).strip()
        out.append({"type": m.group(1).lower(), "key": m.group(2).strip(), **fields})
    return out


def fetch(url: str, accept: str | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    if accept:
        req.add_header("Accept", accept)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def overlap(a: str, b: str) -> float:
    wa, wb = set(norm(a).split()), set(norm(b).split())
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


def check(e: dict) -> tuple[str, str]:
    doi = (e.get("doi") or "").strip().replace("https://doi.org/", "")
    if not doi:
        return "NODOI", f"{e['key']}: no DOI ({e.get('title', '')[:60]})"
    rec = None
    try:
        rec = fetch("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
        title = (rec.get("title") or [""])[0]
        year = str((rec.get("issued", {}).get("date-parts") or [[None]])[0][0])
        container = (rec.get("container-title") or [""])[0]
    except urllib.error.HTTPError as ex:
        if ex.code != 404:
            return "ERROR", f"{e['key']}: crossref HTTP {ex.code} for {doi}"
        try:
            rec = fetch("https://api.datacite.org/dois/" + urllib.parse.quote(doi))["data"]["attributes"]
            title = (rec.get("titles") or [{}])[0].get("title", "")
            year = str(rec.get("publicationYear"))
            container = (rec.get("publisher") or "")
        except Exception as ex2:
            return "DEAD", f"{e['key']}: {doi} not in Crossref or DataCite ({ex2})"
    except Exception as ex:
        return "ERROR", f"{e['key']}: {doi} {ex}"

    msgs = []
    ov = overlap(e.get("title", ""), title)
    if ov < 0.75:
        msgs.append(f"title differs ({ov:.2f})\n      bib: {e.get('title','')[:90]}\n      pub: {title[:90]}")
    if e.get("year") and year and e["year"] not in (year, "n.d.") and abs(int(e["year"]) - int(year)) > 1:
        msgs.append(f"year {e['year']} vs {year}")
    cont = e.get("journal") or e.get("booktitle") or ""
    if cont and container and overlap(cont, container) < 0.5:
        msgs.append(f"venue '{cont[:45]}' vs '{container[:45]}'")
    if msgs:
        return "WARN", f"{e['key']}: " + "; ".join(msgs)
    return "OK", f"{e['key']}: {doi}"


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/neuro/refs_submission.bib")
    items = entries(path.read_text(encoding="utf-8"))
    counts = {}
    for e in items:
        status, msg = check(e)
        counts[status] = counts.get(status, 0) + 1
        if status != "OK":
            print(f"[{status}] {msg}")
        time.sleep(0.2)
    print(f"\n{len(items)} entries: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
