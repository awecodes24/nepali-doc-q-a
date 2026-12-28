
"""
Nepali PDF ingestion pipeline.

Supported document types:
    text    - Digital PDFs with Unicode text
    preeti  - Digital PDFs with legacy Nepali fonts
    ocr     - Scanned PDFs processed using Tesseract

Outputs:
    pages.jsonl
    chunks.jsonl
    failed_pages.jsonl
    failed_files.jsonl

Run from project root:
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
from typing import Any, Iterable

import npttf2utf
import pymupdf

from npttf2utf import FontMapper


# ==================================================
# CONFIGURATION
# ==================================================

LEGACY_FONTS = {
    "preeti": "Preeti",
    "kantipur": "Kantipur",
    "sagarmatha": "Sagarmatha",
    "himali": "FONTASY_HIMALI_TT",
    "pcs nepali": "PCS NEPALI",
    "pcsnepali": "PCS NEPALI",
}

SCAN_IMAGE_SHARE = 0.90

MIN_DEVANAGARI_RATIO = 0.50

OCR_TIMEOUT = 120

MAPPER = FontMapper(
    str(Path(npttf2utf.__file__).resolve().parent / "map.json")
)


# ==================================================
# CUSTOM EXCEPTIONS
# ==================================================

class PDFOpenError(Exception):
    """Raised when a PDF cannot be opened."""


class PageExtractionError(Exception):
    """Raised when a page cannot be extracted."""


class FontConversionError(Exception):
    """Raised when legacy font conversion fails."""


class OCRError(Exception):
    """Raised when OCR processing fails."""


# ==================================================
# 1. DOCUMENT IDENTIFICATION
# ==================================================

def generate_document_id(pdf_path: Path) -> str:
    """
    Generate a SHA-256 ID from PDF contents.

    Read in smaller blocks to avoid loading the
    entire document into memory.
    """

    sha256 = hashlib.sha256()

    with pdf_path.open("rb") as file:
        while block := file.read(1024 * 1024):
            sha256.update(block)

    return sha256.hexdigest()


# ==================================================
# 2. TEXT CLEANING
# ==================================================

def clean_text(text: str) -> str:
    """
    Normalize Unicode and whitespace.

    Preserve meaningful paragraph boundaries.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Canonical Unicode normalization.
    text = unicodedata.normalize("NFC", text)

    # Normalize non-breaking spaces.
    text = text.replace("\u00a0", " ")

    # Standardize newline characters.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Normalize consecutive spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove unnecessary spaces around newlines.
    text = re.sub(r" *\n *", "\n", text)

    # Preserve paragraphs, remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==================================================
# 3. TEXT QUALITY CHECKS
# ==================================================

def devanagari_ratio(text: str) -> float:
    """
    Calculate the proportion of letters and combining
    marks belonging to the Devanagari Unicode block.
    """

    letters = [
        char
        for char in text
        if unicodedata.category(char)[0] in "LM"
    ]

    if not letters:
        return 0.0

    devanagari_count = sum(
        "\u0900" <= char <= "\u097f"
        for char in letters
    )

    return devanagari_count / len(letters)


def find_problems(text: str) -> list[str]:
    """
    Identify pages that deserve manual inspection.

    Quality checks are heuristics, not proof of correctness.
    """

    if not text.strip():
        return ["no text extracted"]

    problems = []

    letters = [
        char
        for char in text
        if unicodedata.category(char)[0] in "LM"
    ]

    ratio = devanagari_ratio(text)

    # Avoid flagging tiny English labels based on a few characters.
    if len(letters) >= 20 and ratio < MIN_DEVANAGARI_RATIO:
        problems.append(
            f"low Devanagari ratio: {ratio:.0%}"
        )

    # Check dates containing a mixture of ASCII and Nepali digits.
    date_pattern = r"[0-9०-९]{4}[-/][0-9०-९]{1,2}[-/][0-9०-९]{1,2}"

    for date in re.findall(date_pattern, text):

        has_ascii = bool(re.search(r"[0-9]", date))
        has_devanagari = bool(re.search(r"[०-९]", date))

        if has_ascii and has_devanagari:
            problems.append(f"suspicious mixed-digit date: {date}")

    return problems


# ==================================================
# 4. LEGACY FONT IDENTIFICATION
# ==================================================

def legacy_font(font_name: str) -> str | None:
    """
    Identify whether a PDF font requires legacy conversion.

    Return the converter name or None.
    """

    name = font_name.lower()

    for marker, converter in LEGACY_FONTS.items():

        if marker in name:
            return converter

    return None


# ==================================================
# 5. PDF TEXT SPAN HANDLING
# ==================================================

def spans_need_space(
    previous_span: dict,
    current_span: dict
) -> bool:
    """
    Estimate whether neighbouring PDF spans have a
    visible word gap based on their bounding boxes.

    Do not add spaces when either span already contains
    the required whitespace.
    """

    previous_text = previous_span.get("text", "")
    current_text = current_span.get("text", "")

    if not previous_text or not current_text:
        return False

    if previous_text[-1].isspace() or current_text[0].isspace():
        return False

    try:
        previous_box = pymupdf.Rect(previous_span["bbox"])
        current_box = pymupdf.Rect(current_span["bbox"])

        gap = current_box.x0 - previous_box.x1

        previous_size = float(previous_span.get("size", 10))
        current_size = float(current_span.get("size", 10))

    except (KeyError, TypeError, ValueError):
        return False

    font_size = max(previous_size, current_size, 1.0)

    # Small threshold for identifying visual word separation.
    threshold = max(1.0, font_size * 0.20)

    return gap > threshold


def extract_digital(page) -> tuple[str, bool, list[str]]:
    """
    Extract digital text from a PDF page.

    Convert only spans belonging to recognized legacy fonts.

    Returns:
        extracted_text
        whether_legacy_conversion_was_used
        converted_font_names
    """

    lines = []

    converted_fonts = set()

    # Dictionary mode provides font information and preserves
    # combining marks needed for proper Nepali text.
    page_data = page.get_text("dict", sort=True)

    for block in page_data["blocks"]:

        # Ignore image blocks.
        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):

            runs = []

            previous_span = None

            for span in line.get("spans", []):

                span_text = span.get("text", "")

                if not span_text:
                    continue

                converter = legacy_font(
                    span.get("font", "")
                )

                # Preserve visual separation between PDF spans.
                if previous_span is not None:
                    if spans_need_space(previous_span, span):
                        span_text = " " + span_text

                # Merge neighbouring spans requiring the same
                # conversion method.
                if runs and runs[-1][0] == converter:

                    runs[-1][1] += span_text

                else:

                    runs.append([converter, span_text])

                previous_span = span

            line_parts = []

            for converter, run_text in runs:

                if converter:

                    try:
                        run_text = MAPPER.map_to_unicode(
                            run_text,
                            from_font=converter
                        )

                    except Exception as error:
                        raise FontConversionError(
                            f"Conversion failed for {converter}: {error}"
                        ) from error

                    # Some Preeti typing conventions encode
                    # a colon as a visarga between digits.
                    run_text = re.sub(
                        r"(?<=[०-९])ः(?=[०-९])",
                        ":",
                        run_text
                    )

                    converted_fonts.add(converter)

                line_parts.append(run_text)

            lines.append("".join(line_parts))

    return (
        "\n".join(lines),
        bool(converted_fonts),
        sorted(converted_fonts)
    )


# ==================================================
# 6. IMAGE COVERAGE AND SCAN DETECTION
# ==================================================

def image_coverage_ratio(page) -> float:
    """
    Calculate the combined image coverage of a page.

    Uses rectangle union area so overlapping images
    are not counted multiple times.
    """

    rectangles = []

    for image_info in page.get_image_info():

        rect = (
            pymupdf.Rect(image_info["bbox"]) & page.rect
        )

        if rect.width > 0 and rect.height > 0:
            rectangles.append(rect)

    if not rectangles:
        return 0.0

    x_coordinates = sorted({
        coordinate
        for rect in rectangles
        for coordinate in (rect.x0, rect.x1)
    })

    total_image_area = 0.0

    # Sweep across horizontal strips.
    for left, right in zip(
        x_coordinates,
        x_coordinates[1:]
    ):

        if right <= left:
            continue

        intervals = [
            (rect.y0, rect.y1)
            for rect in rectangles
            if rect.x0 < right and rect.x1 > left
        ]

        if not intervals:
            continue

        intervals.sort()

        start_y, end_y = intervals[0]

        covered_height = 0.0

        for next_start, next_end in intervals[1:]:

            if next_start <= end_y:

                end_y = max(end_y, next_end)

            else:

                covered_height += end_y - start_y

                start_y, end_y = next_start, next_end

        covered_height += end_y - start_y

        total_image_area += (
            (right - left) * covered_height
        )

    page_area = page.rect.get_area()

    if page_area <= 0:
        return 0.0

    return min(1.0, total_image_area / page_area)


def is_scanned(page, digital_text: str) -> bool:
    """
    Identify probable scanned pages.

    High image coverage alone is not sufficient.
    We also inspect whether useful digital text exists.
    """

    coverage = image_coverage_ratio(page)

    if coverage < SCAN_IMAGE_SHARE:
        return False

    if not digital_text.strip():
        return True

    # A full-page image combined with text that does not
    # resemble Nepali Unicode is a probable scan.
    return (
        devanagari_ratio(digital_text)
        < MIN_DEVANAGARI_RATIO
    )


# ==================================================
# 7. OCR CONFIGURATION
# ==================================================

def setup_ocr(args) -> dict:
    """
    Initialize Tesseract and verify language models.
    This is called only when OCR is actually required.
    """

    program = shutil.which(args.tesseract)

    if program is None:
        raise OCRError(
            "Tesseract not found. Install it or supply "
            "its executable path using --tesseract."
        )

    languages = [
        language.strip()
        for language in args.ocr_lang.split("+")
        if language.strip()
    ]

    if not languages:
        raise OCRError("No OCR languages configured.")

    # Prefer locally downloaded language models.
    model_args = []

    if all(
        (args.tessdata / f"{language}.traineddata").is_file()
        for language in languages
    ):

        model_args = [
            "--tessdata-dir",
            str(args.tessdata)
        ]

    try:

        listing = subprocess.run(
            [program, *model_args, "--list-langs"],
            capture_output=True,
            timeout=30
        )

    except (OSError, subprocess.TimeoutExpired) as error:

        raise OCRError(
            f"Could not inspect Tesseract languages: {error}"
        ) from error

    if listing.returncode != 0:
        raise OCRError(
            listing.stderr.decode("utf-8", errors="replace")
        )

    available = (
        listing.stdout + listing.stderr
    ).decode("utf-8", errors="replace").split()

    missing = [
        language
        for language in languages
        if language not in available
    ]

    if missing:

        raise OCRError(
            f"Missing Tesseract language models: {missing}. "
            f"Expected models: {', '.join(missing)}."
        )

    print(
        f"OCR configured: {args.ocr_lang}, "
        f"{args.dpi} DPI"
    )

    return {
        "program": program,
        "lang": args.ocr_lang,
        "dpi": args.dpi,
        "model_args": model_args,
        "timeout": args.timeout
    }


def get_ocr_config(args, state: dict) -> dict:
    """Cache OCR configuration so it initializes only once."""

    if state.get("config") is not None:
        return state["config"]

    if state.get("error") is not None:
        raise OCRError(state["error"])

    try:

        state["config"] = setup_ocr(args)

        return state["config"]

    except OCRError as error:

        state["error"] = str(error)

        raise


# ==================================================
# 8. OCR PAGE PROCESSING
# ==================================================

def ocr_page(page, ocr: dict) -> str:
    """
    Render one PDF page and send its image to Tesseract.
    """

    try:

        png = page.get_pixmap(
            dpi=ocr["dpi"]
        ).tobytes("png")

    except (RuntimeError, ValueError) as error:

        raise OCRError(
            f"Could not render page for OCR: {error}"
        ) from error

    command = [
        ocr["program"],
        "stdin",
        "stdout",
        "-l",
        ocr["lang"],
        "--dpi",
        str(ocr["dpi"]),
        *ocr["model_args"]
    ]

    try:

        result = subprocess.run(
            command,
            input=png,
            capture_output=True,
            timeout=ocr["timeout"]
        )

    except subprocess.TimeoutExpired as error:

        raise OCRError("Tesseract OCR timed out.") from error

    except OSError as error:

        raise OCRError(
            f"Could not execute Tesseract: {error}"
        ) from error

    if result.returncode != 0:

        raise OCRError(
            result.stderr.decode(
                "utf-8",
                errors="replace"
            )
        )

    return result.stdout.decode(
        "utf-8",
        errors="replace"
    )


# ==================================================
# 9. PAGE EXTRACTION ROUTER
# ==================================================

def extract_page(
    page,
    args,
    ocr_state: dict
) -> tuple[str, str, list[str]]:
    """
    Automatically choose the appropriate extraction route.

    Returns:
        extracted_text
        extraction_method
        converted_fonts
    """

    try:

        digital_text, converted, converted_fonts = (
            extract_digital(page)
        )

        digital_text = clean_text(digital_text)

        scanned = is_scanned(page, digital_text)

    except FontConversionError:
        raise

    except (RuntimeError, ValueError, KeyError, TypeError) as error:

        raise PageExtractionError(
            f"Digital extraction failed: {error}"
        ) from error

    # Use digital extraction when it appears reliable.
    if digital_text and not scanned:

        method = "preeti" if converted else "text"

        return digital_text, method, converted_fonts

    # Scanned, empty or unreliable pages use OCR.
    ocr = get_ocr_config(args, ocr_state)

    try:

        raw_text = ocr_page(page, ocr)

        text = clean_text(raw_text)

    except OCRError:
        raise

    return text, "ocr", []


# ==================================================
# 10. TEXT CHUNKING
# ==================================================

def create_chunks(
    text: str,
    chunk_size: int = 250,
    overlap: int = 40
) -> list[str]:
    """
    Split text into overlapping word-based chunks.

    chunk_size: Maximum whitespace-separated words.
    overlap: Shared words between consecutive chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be smaller than chunk_size"
        )

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = min(start + chunk_size, len(words))

        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

    return chunks


# ==================================================
# 11. JSONL OUTPUT
# ==================================================

def write_jsonl(
    path: Path,
    records: Iterable[dict[str, Any]]
) -> None:
    """
    Write UTF-8 JSON Lines atomically.

    A temporary file prevents partially written output
    from replacing the previous complete output.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_name(
        path.name + ".tmp"
    )

    try:

        with temporary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            for record in records:

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

        temporary_path.replace(path)

    except Exception:

        temporary_path.unlink(missing_ok=True)

        raise


# ==================================================
# 12. PROCESS ONE PDF
# ==================================================

def process_pdf(
    pdf_path: Path,
    args,
    ocr_state: dict
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Process a complete PDF.

    Individual page failures do not discard successful pages.

    Returns:
        page_records
        chunk_records
        failed_page_records
    """

    document_id = generate_document_id(pdf_path)

    try:

        document = pymupdf.open(pdf_path)

    except (OSError, RuntimeError) as error:

        raise PDFOpenError(
            f"Cannot open {pdf_path.name}: {error}"
        ) from error

    page_records = []
    chunk_records = []
    failed_page_records = []

    with document:

        print(
            f"\nProcessing {pdf_path.name} "
            f"({document.page_count} pages)"
        )

        for page_number, page in enumerate(
            document,
            start=1
        ):

            # ------------------------------------------
            # Extract individual page.
            # ------------------------------------------

            try:

                text, method, converted_fonts = extract_page(
                    page,
                    args,
                    ocr_state
                )

            except (
                OCRError,
                PageExtractionError,
                FontConversionError
            ) as error:

                failed_page_records.append({
                    "document_id": document_id,
                    "filename": pdf_path.name,
                    "page_number": page_number,
                    "error_type": type(error).__name__,
                    "error": str(error)
                })

                print(
                    f"  Page {page_number}: FAILED - {error}"
                )

                # Continue to the next page.
                continue

            # ------------------------------------------
            # Check extraction quality.
            # ------------------------------------------

            problems = find_problems(text)

            quality_status = (
                "needs_review"
                if problems
                else "good"
            )

            eligible = not problems

            base = {
                "document_id": document_id,
                "filename": pdf_path.name,
                "page_number": page_number,
                "method": method,
                "conversion_fonts": converted_fonts,
                "quality_status": quality_status,
                "eligible_for_embedding": eligible
            }

            # ------------------------------------------
            # Preserve page record.
            # ------------------------------------------

            page_records.append({
                **base,
                "text": text,
                "problems": problems
            })

            status = (
                ", ".join(problems)
                if problems
                else "ok"
            )

            print(
                f"  Page {page_number:>3} "
                f"{method:<7} {quality_status:<12} {status}"
            )

            # ------------------------------------------
            # Generate page-level chunks.
            # ------------------------------------------

            for chunk_index, chunk in enumerate(
                create_chunks(text),
                start=1
            ):

                chunk_records.append({
                    "chunk_id": (
                        f"{document_id}:"
                        f"{page_number}:"
                        f"{chunk_index}"
                    ),
                    **base,
                    "chunk_index": chunk_index,
                    "content": chunk,
                    "word_count": len(chunk.split()),
                    "problems": problems
                })

    return (
        page_records,
        chunk_records,
        failed_page_records
    )


# ==================================================
# 13. MAIN APPLICATION
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Nepali PDF ingestion pipeline"
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/raw")
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed")
    )

    parser.add_argument(
        "--tessdata",
        type=Path,
        default=Path("tessdata")
    )

    parser.add_argument(
        "--tesseract",
        default="tesseract"
    )

    parser.add_argument(
        "--ocr-lang",
        default="nep+eng"
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=200
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=OCR_TIMEOUT
    )

    args = parser.parse_args()

    # ----------------------------------------------
    # Validate configuration.
    # ----------------------------------------------

    if not args.input_dir.is_dir():

        raise SystemExit(
            f"Input directory not found: {args.input_dir}"
        )

    if args.dpi <= 0:
        raise SystemExit("DPI must be positive.")

    if args.timeout <= 0:
        raise SystemExit("OCR timeout must be positive.")

    pdf_files = sorted(
        path
        for path in args.input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        raise SystemExit("No PDF files found.")

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # OCR configuration is initialized lazily.
    ocr_state = {
        "config": None,
        "error": None
    }

    all_pages = []
    all_chunks = []
    failed_pages = []
    failed_files = []

    processed_files = 0

    # ----------------------------------------------
    # Process each PDF independently.
    # ----------------------------------------------

    for pdf_path in pdf_files:

        try:

            pages, chunks, page_errors = process_pdf(
                pdf_path,
                args,
                ocr_state
            )

            all_pages.extend(pages)
            all_chunks.extend(chunks)
            failed_pages.extend(page_errors)

            processed_files += 1

        except (OSError, PDFOpenError) as error:

            failed_files.append({
                "filename": pdf_path.name,
                "error_type": type(error).__name__,
                "error": str(error)
            })

            print(
                f"\nFailed PDF: {pdf_path.name}: {error}"
            )

    # ----------------------------------------------
    # Save outputs.
    # ----------------------------------------------

    write_jsonl(
        args.output_dir / "pages.jsonl",
        all_pages
    )

    write_jsonl(
        args.output_dir / "chunks.jsonl",
        all_chunks
    )

    write_jsonl(
        args.output_dir / "failed_pages.jsonl",
        failed_pages
    )

    write_jsonl(
        args.output_dir / "failed_files.jsonl",
        failed_files
    )

    # ----------------------------------------------
    # Generate summary.
    # ----------------------------------------------

    methods = [
        page["method"]
        for page in all_pages
    ]

    review_pages = [
        page
        for page in all_pages
        if page["quality_status"] == "needs_review"
    ]

    eligible_chunks = sum(
        chunk["eligible_for_embedding"]
        for chunk in all_chunks
    )

    review_chunks = len(all_chunks) - eligible_chunks

    print("\n========== INGESTION SUMMARY ==========")

    print(f"PDF files discovered: {len(pdf_files)}")
    print(f"PDF files processed: {processed_files}")
    print(f"PDF files failed: {len(failed_files)}")

    print(f"\nPages extracted: {len(all_pages)}")
    print(f"Failed pages: {len(failed_pages)}")

    print(f"\nUnicode pages: {methods.count('text')}")
    print(f"Legacy converted pages: {methods.count('preeti')}")
    print(f"OCR pages: {methods.count('ocr')}")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"Embedding-eligible chunks: {eligible_chunks}")
    print(f"Chunks needing review: {review_chunks}")

    print(f"\nPages requiring review: {len(review_pages)}")

    print(f"\nOutput directory: {args.output_dir}")

    # Partial output has been saved, but a nonzero exit
    # tells automation that ingestion was incomplete.
    if failed_files or failed_pages:
        raise SystemExit(1)


# ==================================================
# APPLICATION ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
