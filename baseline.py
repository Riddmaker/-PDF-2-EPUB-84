"""
baseline.py — Phase 1 pipeline: PDF → docling → Markdown → pandoc → EPUB 3

Usage:
    python baseline.py path/to/book.pdf

Output (written to artefacts/):
    raw_extraction.md   — docling Markdown output
    assets/             — extracted images, referenced from the Markdown
    output.epub         — compiled EPUB 3 (pandoc)
    epubcheck.txt       — epubcheck validation report

Requirements:
    - pandoc installed and on PATH  (https://pandoc.org/installing.html)
    - epubcheck installed and on PATH  (https://github.com/w3c/epubcheck/releases)
    - Python deps in .venv: docling
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ARTEFACTS = Path(__file__).parent / "artefacts"


# ---------------------------------------------------------------------------
# Step 1: docling extraction
# ---------------------------------------------------------------------------

def extract(pdf_path: Path) -> tuple[str, list[tuple[str, bytes]]]:
    """
    Run docling on the given PDF.
    Returns (markdown_text, [(filename, image_bytes), ...]).
    """
    print(f"\n[1/3] Extracting with docling: {pdf_path.name}")
    print("      This can take 30–120 seconds for a full book …")
    t0 = time.time()

    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    doc = result.document

    # --- Markdown ---
    # ImageRefMode.REFERENCED writes ![](assets/image_N.png) style links.
    # We then save the actual images ourselves below.
    try:
        from docling.datamodel.document import ImageRefMode
        md_text = doc.export_to_markdown(image_mode=ImageRefMode.REFERENCED)
    except (ImportError, TypeError):
        # Older docling builds may not accept image_mode — fall back gracefully
        md_text = doc.export_to_markdown()

    # --- Images ---
    images: list[tuple[str, bytes]] = []
    try:
        for i, pic in enumerate(doc.pictures):
            img = pic.get_image(doc)
            if img is None:
                continue
            import io
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            images.append((f"image_{i}.png", buf.getvalue()))
    except Exception as exc:
        print(f"      Warning: could not extract images ({exc})")

    elapsed = time.time() - t0
    print(f"      Done in {elapsed:.1f}s — {len(md_text):,} chars, {len(images)} image(s)")
    return md_text, images


# ---------------------------------------------------------------------------
# Step 2: save Markdown + assets
# ---------------------------------------------------------------------------

def save_extraction(md_text: str, images: list[tuple[str, bytes]]) -> Path:
    """
    Write raw_extraction.md and assets/ to the artefacts folder.
    Returns the path to the saved .md file.
    """
    ARTEFACTS.mkdir(exist_ok=True)
    assets_dir = ARTEFACTS / "assets"
    assets_dir.mkdir(exist_ok=True)

    # Save images
    for filename, data in images:
        (assets_dir / filename).write_bytes(data)

    # Fix image paths in markdown: docling may produce various reference styles.
    # Normalise them to assets/image_N.png which is where we saved them.
    import re
    md_text = re.sub(
        r'!\[([^\]]*)\]\((?:.*/)?(image_\d+\.(?:png|jpg|jpeg|svg))\)',
        r'![\1](assets/\2)',
        md_text,
    )

    md_path = ARTEFACTS / "raw_extraction.md"
    md_path.write_text(md_text, encoding="utf-8")
    print(f"      Saved: {md_path}")
    if images:
        print(f"      Saved: {assets_dir} ({len(images)} file(s))")
    return md_path


# ---------------------------------------------------------------------------
# Step 3: pandoc → EPUB 3
# ---------------------------------------------------------------------------

def compile_epub(md_path: Path) -> Path:
    """
    Run pandoc on the extracted Markdown and produce output.epub.
    Pandoc is invoked from the artefacts/ directory so relative asset
    paths (assets/image_N.png) resolve correctly.
    """
    print(f"\n[2/3] Compiling EPUB with pandoc …")

    epub_path = ARTEFACTS / "output.epub"

    cmd = [
        "pandoc",
        md_path.name,           # relative — pandoc runs from ARTEFACTS
        "--from", "markdown",
        "--to", "epub3",
        "--toc",
        "--standalone",
        "--output", epub_path.name,
        "--resource-path", ".",
    ]

    try:
        result = subprocess.run(
            cmd,
            cwd=ARTEFACTS,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print("  ERROR: pandoc not found on PATH.")
        print("  Install it from https://pandoc.org/installing.html")
        print("  On Windows: winget install --id JohnMacFarlane.Pandoc")
        sys.exit(1)

    if result.returncode != 0:
        print(f"  pandoc exited with code {result.returncode}")
        print(result.stderr)
        sys.exit(1)

    if result.stderr:
        print(f"  pandoc warnings:\n{result.stderr.strip()}")

    print(f"      Saved: {epub_path}")
    return epub_path


# ---------------------------------------------------------------------------
# Step 4: epubcheck validation
# ---------------------------------------------------------------------------

def validate_epub(epub_path: Path) -> bool:
    """
    Run epubcheck on the compiled EPUB.
    Writes the report to artefacts/epubcheck.txt and prints a summary.
    Returns True if no errors were found.
    """
    print(f"\n[3/3] Validating with epubcheck …")

    report_path = ARTEFACTS / "epubcheck.txt"

    try:
        result = subprocess.run(
            ["epubcheck", str(epub_path)],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print("  WARNING: epubcheck not found on PATH — skipping validation.")
        print("  Install it from https://github.com/w3c/epubcheck/releases")
        print("  On Windows with Scoop: scoop install epubcheck")
        return False

    output = result.stdout + result.stderr
    report_path.write_text(output, encoding="utf-8")

    # epubcheck writes results to stderr; exit code 0 = valid
    if result.returncode == 0:
        print("      ✓ Valid EPUB 3 — no errors")
        return True
    else:
        # Count errors vs warnings for a readable summary
        errors   = output.count("ERROR(")
        warnings = output.count("WARNING(")
        print(f"      ✗ {errors} error(s), {warnings} warning(s)")
        print(f"      Full report: {report_path}")
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PDF → Markdown (docling) → EPUB 3 (pandoc) baseline pipeline"
    )
    parser.add_argument("pdf", help="Path to the input PDF file")
    args = parser.parse_args()

    pdf_path = Path(args.pdf).resolve()

    if not pdf_path.exists():
        print(f"ERROR: File not found: {pdf_path}")
        sys.exit(1)

    if pdf_path.suffix.lower() != ".pdf":
        print(f"ERROR: Expected a .pdf file, got: {pdf_path.suffix}")
        sys.exit(1)

    print("=" * 60)
    print(f"  PDF-2-EPUB-84 — Baseline Pipeline")
    print(f"  Input:  {pdf_path.name}")
    print(f"  Output: {ARTEFACTS.resolve()}")
    print("=" * 60)

    # Clear previous artefacts so we start clean
    if ARTEFACTS.exists():
        shutil.rmtree(ARTEFACTS)

    # Run the pipeline
    md_text, images = extract(pdf_path)
    md_path         = save_extraction(md_text, images)
    epub_path       = compile_epub(md_path)
    valid           = validate_epub(epub_path)

    print("\n" + "=" * 60)
    print(f"  raw_extraction.md : {ARTEFACTS / 'raw_extraction.md'}")
    print(f"  output.epub       : {epub_path}")
    print(f"  epubcheck         : {'✓ valid' if valid else '✗ see epubcheck.txt'}")
    print("=" * 60)

    if not valid:
        sys.exit(1)


if __name__ == "__main__":
    main()
