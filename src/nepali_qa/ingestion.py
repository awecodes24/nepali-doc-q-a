"""
Nepali PDF ingestion.

Each page takes one of three routes:
    text    digital page with Unicode text
    preeti  digital page typed in a legacy font, converted to Unicode
    ocr     scanned page, read with Tesseract

Writes pages.jsonl, chunks.jsonl, failed_pages.jsonl and failed_files.jsonl.

Run from the project root:
    python src/nepali_qa/ingestion.py
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import npttf2utf
import pymupdf
from npttf2utf import FontMapper


# ==================================================
# CONFIGURATION
# ==================================================

# Text found in a PDF font name -> converter name in npttf2utf
LEGACY_FONTS = {
    "preeti": "Preeti",
    "kantipur": "Kantipur",
    "sagarmatha": "Sagarmatha",
    "himali": "FONTASY_HIMALI_TT",
    "pcs nepali": "PCS NEPALI",
    "pcsnepali": "PCS NEPALI",
}

SCAN_IMAGE_SHARE = 0.90      # one image covering this much of a page
MIN_DEVANAGARI_RATIO = 0.50
WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

MAPPER = FontMapper(str(Path(npttf2utf.__file__).parent / "map.json"))


class OCRError(Exception):
    """Raised when Tesseract fails on a page."""


# ==================================================
# 1. IDENTIFY AND CLEAN
# ==================================================

def generate_document_id(pdf_path: Path) -> str:
    """SHA-256 of the file contents, read in 1 MB blocks."""
    sha256 = hashlib.sha256()

    with pdf_path.open("rb") as file:
        while block := file.read(1024 * 1024):
            sha256.update(block)

    return sha256.hexdigest()


def clean_text(text: str) -> str:
    """Normalize Unicode and whitespace, keeping paragraph breaks."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Preeti typists often type ":" as a visarga: २ः०० -> २:००
    text = re.sub(r"(?<=[०-९])ः(?=[०-९])", ":", text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==================================================
# 2. QUALITY CHECKS
# ==================================================

def count_letters(text: str) -> int:
    """Letters and vowel marks. "े".isalpha() is False, so use categories."""
    return sum(unicodedata.category(c)[0] in "LM" for c in text)


def devanagari_ratio(text: str) -> float:
    """Share of letters and vowel marks that are Devanagari."""
    total = count_letters(text)

    if total == 0:
        return 0.0

    nepali = "".join(c for c in text if "\u0900" <= c <= "\u097f")

    return count_letters(nepali) / total


def check_quality(text: str) -> tuple[list[str], bool]:
    """
    Return (problems, eligible_for_embedding).

    Any problem means "compare this page with the original".
    Only unreadable pages are kept out of search.
    """
    if not text:
        return ["no text extracted"], False

    problems = []
    eligible = True
    ratio = devanagari_ratio(text)

    if count_letters(text) >= 20 and ratio < MIN_DEVANAGARI_RATIO:
        problems.append(f"only {ratio:.0%} Devanagari")
        eligible = False

    # A number mixing both digit sets (amount, date, phone) is an OCR misread.
    # A wrong Nepali digit (५ read as ४) cannot be caught here.
    numbers = re.findall(r"[0-9०-९]+(?:[,./:-][0-9०-९]+)*", text)

    for number in sorted(set(numbers)):
        if re.search(r"[0-9]", number) and re.search(r"[०-९]", number):
            problems.append(f"suspicious number {number}")

    return problems, eligible


# ==================================================
# 3. DIGITAL PAGES
# ==================================================

def legacy_font(font_name: str):
    """Return the converter name for a legacy font, or None."""
    name = font_name.lower()

    for marker, converter in LEGACY_FONTS.items():
        if marker in name:
            return converter

    return None


def extract_digital(page) -> tuple[str, list[str]]:
    """
    Read the text layer, converting only the legacy-font runs.

    Returns (text, converters used).
    """
    lines = []
    used = set()

    # "dict" mode gives the font of each span. (Plain "text" mode with
    # sort=True drops the zero-width vowel marks.)
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):

            # Merge neighbouring spans of the same kind, so the converter
            # sees whole words
            runs = []

            for span in line["spans"]:
                converter = legacy_font(span["font"])

                if runs and runs[-1][0] == converter:
                    runs[-1][1] += span["text"]
                else:
                    runs.append([converter, span["text"]])

            parts = []

            for converter, text in runs:
                if converter:
                    used.add(converter)
                    text = MAPPER.map_to_unicode(text, from_font=converter)

                parts.append(text)

            lines.append("".join(parts))

    return "\n".join(lines), sorted(used)


# ==================================================
# 4. SCANNED PAGES
# ==================================================

def has_full_page_image(page) -> bool:
    needed = SCAN_IMAGE_SHARE * page.rect.get_area()

    return any(
        pymupdf.Rect(image["bbox"]).get_area() >= needed
        for image in page.get_image_info()
    )


def setup_ocr(args) -> dict:
    """
    Find Tesseract and its language models.

    Stops the run before anything is processed or overwritten.
    """
    program = shutil.which(args.tesseract)

    if program is None and Path(WINDOWS_TESSERACT).is_file():
        program = WINDOWS_TESSERACT

    if program is None:
        raise SystemExit(
            "Tesseract not found. Install it or pass --tesseract PATH."
        )

    languages = args.ocr_lang.split("+")

    # Prefer models downloaded into ./tessdata over the installed ones
    model_args = []

    if all(
        (args.tessdata / f"{lang}.traineddata").is_file()
        for lang in languages
    ):
        model_args = ["--tessdata-dir", str(args.tessdata)]

    listing = subprocess.run(
        [program, *model_args, "--list-langs"],
        capture_output=True,
        timeout=30
    )
    installed = (listing.stdout + listing.stderr).decode(
        "utf-8", errors="replace"
    ).split()

    missing = [lang for lang in languages if lang not in installed]

    if missing:
        needed = " and ".join(f"{lang}.traineddata" for lang in languages)
        raise SystemExit(
            f"Tesseract has no model for: {', '.join(missing)}. "
            f"Download {needed} into {args.tessdata}/"
        )

    source = str(args.tessdata) if model_args else "installed with Tesseract"
    print(f"OCR: {args.ocr_lang}, {args.dpi} DPI, model: {source}")

    return {
        "program": program,
        "lang": args.ocr_lang,
        "dpi": args.dpi,
        "timeout": args.timeout,
        "model_args": model_args,
    }


def ocr_page(page, ocr: dict) -> str:
    """Render the page to an image and read it with Tesseract."""
    png = page.get_pixmap(dpi=ocr["dpi"]).tobytes("png")

    result = subprocess.run(
        [
            ocr["program"], "stdin", "stdout",
            "-l", ocr["lang"],
            "--dpi", str(ocr["dpi"]),
            *ocr["model_args"],
        ],
        input=png,
        capture_output=True,
        timeout=ocr["timeout"]
    )

    if result.returncode != 0:
        raise OCRError(result.stderr.decode("utf-8", errors="replace"))

    return result.stdout.decode("utf-8", errors="replace")


def extract_page(page, ocr: dict) -> tuple[str, str, list[str]]:
    """Pick a route for one page. Returns (text, method, converters used)."""
    text, fonts = extract_digital(page)
    text = clean_text(text)

    # A full-page image with a tiny or junk text layer is a scan.
    # A full-page background behind real Nepali text is not.
    looks_real = (
        count_letters(text) >= 100
        and devanagari_ratio(text) >= MIN_DEVANAGARI_RATIO
    )

    if text and (looks_real or not has_full_page_image(page)):
        return text, "preeti" if fonts else "text", fonts

    return clean_text(ocr_page(page, ocr)), "ocr", []


# ==================================================
# 5. CHUNKING AND OUTPUT
# ==================================================

def create_chunks(
    text: str,
    chunk_size: int = 250,
    overlap: int = 40
) -> list[str]:
    """Split text into overlapping chunks, counted in words."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    chunks = []

    for start in range(0, len(words), chunk_size - overlap):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

    return chunks


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write to a temporary file first, so output is never half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    temporary.replace(path)


# ==================================================
# 6. PROCESS ONE PDF
# ==================================================

def process_pdf(pdf_path: Path, document_id: str, ocr: dict):
    """Return (page_records, chunk_records, failed_page_records)."""
    pages, chunks, failures = [], [], []

    with pymupdf.open(pdf_path) as document:
        print(f"\n{pdf_path.name} ({document.page_count} pages)")

        for page_number, page in enumerate(document, start=1):
            location = {
                "document_id": document_id,
                "filename": pdf_path.name,
                "page_number": page_number,
            }

            # One bad page must not lose the others
            try:
                text, method, fonts = extract_page(page, ocr)
            except Exception as error:
                failures.append({
                    **location,
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
                print(f"  page {page_number:>3}  FAILED  {error}")
                continue

            problems, eligible = check_quality(text)

            base = {
                **location,
                "method": method,
                "conversion_fonts": fonts,
                "quality_status": "needs_review" if problems else "good",
                "eligible_for_embedding": eligible,
                "problems": problems,
            }

            pages.append({**base, "text": text})

            status = ", ".join(problems) if problems else "ok"
            print(f"  page {page_number:>3}  {method:<6}  {status}")

            for index, content in enumerate(create_chunks(text), start=1):
                chunks.append({
                    "chunk_id": f"{document_id}:{page_number}:{index}",
                    **base,
                    "chunk_index": index,
                    "content": content,
                    "word_count": len(content.split()),
                })

    return pages, chunks, failures


# ==================================================
# 7. MAIN
# ==================================================

def main():
    parser = argparse.ArgumentParser(description="Nepali PDF ingestion")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/processed")
    )
    parser.add_argument("--tessdata", type=Path, default=Path("tessdata"))
    parser.add_argument("--tesseract", default="tesseract")
    parser.add_argument("--ocr-lang", default="Devanagari+eng")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {args.input_dir}")

    pdf_files = sorted(
        path for path in args.input_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        raise SystemExit("No PDF files found.")

    ocr = setup_ocr(args)

    pages, chunks, failed_pages, failed_files = [], [], [], []
    seen = {}        # document_id -> first file with that content
    duplicates = 0

    for pdf_path in pdf_files:
        try:
            document_id = generate_document_id(pdf_path)

            if document_id in seen:
                duplicates += 1
                print(f"\nSkipping {pdf_path.name}: "
                      f"same content as {seen[document_id]}")
                continue

            new_pages, new_chunks, new_failures = process_pdf(
                pdf_path, document_id, ocr
            )
        except Exception as error:
            failed_files.append({
                "filename": pdf_path.name,
                "error_type": type(error).__name__,
                "error": str(error),
            })
            print(f"\nFAILED {pdf_path.name}: {error}")
            continue

        seen[document_id] = pdf_path.name
        pages += new_pages
        chunks += new_chunks
        failed_pages += new_failures

    for name, records in [
        ("pages", pages),
        ("chunks", chunks),
        ("failed_pages", failed_pages),
        ("failed_files", failed_files),
    ]:
        write_jsonl(args.output_dir / f"{name}.jsonl", records)

    methods = [page["method"] for page in pages]
    review = [page for page in pages if page["problems"]]
    eligible = sum(chunk["eligible_for_embedding"] for chunk in chunks)

    print("\n========== SUMMARY ==========")
    print(f"PDF files: {len(pdf_files)}, failed: {len(failed_files)}, "
          f"duplicates skipped: {duplicates}")
    print(f"Pages: {len(pages)} "
          f"(text {methods.count('text')}, "
          f"preeti {methods.count('preeti')}, "
          f"ocr {methods.count('ocr')}), failed: {len(failed_pages)}")
    print(f"Chunks: {len(chunks)}, eligible for search: {eligible}")
    print(f"Pages to check: {len(review)}")

    for page in review:
        print(f"  {page['filename']} p{page['page_number']}: "
              f"{', '.join(page['problems'])}")

    if failed_files or failed_pages:
        raise SystemExit(1)


if __name__ == "__main__":
    main()