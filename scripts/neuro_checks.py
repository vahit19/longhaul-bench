"""Measure the Neurocomputing submission against the journal's own limits.

Every limit here comes from the Neurocomputing guide for authors (updated 9 Dec 2026): abstract at
most 250 words, 1 to 7 keywords, highlights 3 to 5 bullets of at most 85 characters including
spaces, numbered sections, references numbered in square brackets, a data statement, a CRediT
statement and a generative-AI declaration before the reference list. The script measures the source
rather than assuming it, and reports the compiled page count from the build log.

Usage: python scripts/neuro_checks.py
"""

from __future__ import annotations

import pathlib
import re
import sys

PAPER = pathlib.Path(__file__).resolve().parents[1] / "paper" / "neuro"
TEX = PAPER / "Neurocomputing_Manuscript.tex"
HIGH = PAPER / "highlights_items.tex"

ok = True


def check(label: str, passed: bool, detail: str = "") -> None:
    global ok
    ok &= passed
    print(f"[{'PASS' if passed else 'FAIL'}] {label}{(' - ' + detail) if detail else ''}")


def strip_tex(s: str) -> str:
    """Plain text of a LaTeX fragment, for counting words and characters as a reader sees them."""
    s = re.sub(r"\\(?:cite[tp]?\*?|ref|label|eqref)\{[^}]*\}", "", s)
    s = re.sub(r"\\[a-zA-Z@]+\s*", " ", s)
    s = s.replace("\\%", "%").replace("$", "").replace("{", "").replace("}", "")
    s = s.replace("--", "-").replace("~", " ")
    return re.sub(r"\s+", " ", s).strip()


def between(text: str, env: str) -> str:
    m = re.search(r"\\begin\{%s\}(.*?)\\end\{%s\}" % (env, env), text, re.S)
    return m.group(1) if m else ""


def main() -> int:
    text = TEX.read_text(encoding="utf-8")

    words = strip_tex(between(text, "abstract")).split()
    check("abstract <= 250 words", len(words) <= 250, f"{len(words)} words")

    kw = [k.strip() for k in between(text, "keyword").split("\\sep") if k.strip()]
    check("1-7 keywords", 1 <= len(kw) <= 7, f"{len(kw)}: {', '.join(kw)}")
    bad_kw = [k for k in kw if re.search(r"\b(and|of)\b", k)]
    check("no keyword joins words with 'and'/'of'", not bad_kw, ", ".join(bad_kw))

    items = [strip_tex(l) for l in HIGH.read_text(encoding="utf-8").splitlines()
             if l.strip().startswith("\\item")]
    check("3-5 highlights", 3 <= len(items) <= 5, f"{len(items)}")
    for it in items:
        check(f"highlight <= 85 chars ({len(it)})", len(it) <= 85, it)

    for needle, label in (
            (r"\\section\*?\{Data availability", "data availability statement"),
            (r"CRediT|\\section\*?\{Author contributions", "CRediT author statement"),
            (r"Declaration of generative AI", "generative-AI declaration"),
            (r"\\section\*?\{Declaration of competing interest", "competing-interest statement"),
            (r"\\section\*?\{Funding|did not receive any specific grant", "funding statement")):
        check(label, re.search(needle, text) is not None)

    check("numbered citation style", "elsarticle-num" in text)
    check("no author-year citet left", "\\citet{" not in text)
    check("no placeholder left", "PLACEHOLDER" not in text and "\\tbd{" not in text)

    log = PAPER / "Neurocomputing_Manuscript.log"
    if log.exists():
        m = re.search(r"Output written on .*? \((\d+) pages", log.read_text(encoding="utf-8",
                                                                            errors="replace"))
        print(f"[INFO] compiled pages: {m.group(1) if m else 'unknown'}")
    print(f"[INFO] abstract words {len(words)}, highlights {len(items)}, keywords {len(kw)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
