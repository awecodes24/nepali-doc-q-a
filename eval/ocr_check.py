"""
Compare OCR settings on 30 facts read by eye from four scanned pages.

Run from the project root:
    python eval/ocr_check.py
"""

import re
import sys
from argparse import Namespace
from pathlib import Path

import pymupdf

from nepali_qa import ingestion

SEAL = "seal-bandi-darbhau-patra-swikrit-garne-aasayako-suchana.pdf"

# (file, page) -> {fact: times it appears on the page}, written without spaces
FACTS = {
    (SEAL, 1): {"८,६५,०३८": 1, "५२०९२१": 1, "५२०१८९": 1, "२०८३/०९/०६": 1,
                "२०८३/०८/०९": 1, "२०६३": 1, "दफा२७": 1},
    ("Notice-13.pdf", 1): {"५७१९६४१": 1, "२०८३/०९/०८": 2, "३५१५": 1,
                           "१३/०८३/८४": 1},
    ("Nepali_notice.pdf", 1): {"२०८३/०४/२१": 1, "श्रावण२५": 1, "०९:००": 1,
                               "भाद्र१५": 2, "भाद्र२२": 1, "५:००": 3,
                               "५०प्रतिशत": 4},
    ("Nepali_notice.pdf", 5): {"५०औं": 2, "५०%": 1, "२००": 1, "०.२५": 1},
}
SETTINGS = [
    ("nep+eng", 200),
    ("nep+eng", 300),
]


def times_found(fact: str, text: str) -> int:
    """Count a fact, without letting ५० match inside १५०."""
    pattern = re.escape(fact)

    if fact[0].isdecimal():
        pattern = r"(?<!\d)" + pattern
    if fact[-1].isdecimal():
        pattern += r"(?!\d)"

    return len(re.findall(pattern, text))


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    for lang, dpi in SETTINGS:
        ocr = ingestion.setup_ocr(Namespace(
            tesseract="tesseract", ocr_lang=lang,
            tessdata=Path("tessdata"), dpi=dpi, timeout=120,
        ))
        found, total, missed = 0, 0, []

        for (filename, number), facts in FACTS.items():
            with pymupdf.open(Path("data/raw") / filename) as document:
                text = ingestion.clean_text(
                    ingestion.ocr_page(document[number - 1], ocr)
                )

            text = re.sub(r"[\s\u200c\u200d]", "", text)

            for fact, expected in facts.items():
                hits = min(times_found(fact, text), expected)
                found += hits
                total += expected

                if hits < expected:
                    missed.append(fact)

        print(f"  {found}/{total} facts read correctly; missed: {' '.join(missed)}")


if __name__ == "__main__":
    main()
