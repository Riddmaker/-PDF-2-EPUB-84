"""
baseline.py -- Phase 1 pipeline: PDF -> extraction -> Markdown -> pandoc -> EPUB 3

Usage:
    python baseline.py path/to/book.pdf

Extraction modes (set in .env):
    CLOUD_MODE=0  — local docling VLM (SmolDocling or Granite, GPU required)
    CLOUD_MODE=1  — Mistral OCR cloud API (requires MISTRAL_API_KEY in .env)

Output (written to artefacts/):
    raw_extraction.md   — extracted Markdown
    assets/             — extracted images (local mode only)
    output.epub         — compiled EPUB 3 (pandoc)
    epubcheck.txt       — epubcheck validation report

Requirements:
    - pandoc installed and on PATH  (https://pandoc.org/installing.html)
    - epubcheck installed and on PATH  (https://github.com/w3c/epubcheck/releases)
    - Python deps in .venv: see requirements.txt
    - .env file with CLOUD_MODE and (optionally) MISTRAL_API_KEY
"""
import os
# Load .env before anything else so CLOUD_MODE and API keys are available.
from dotenv import load_dotenv
load_dotenv()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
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

def _detect_gpu() -> tuple[bool, int]:
    """
    Returns (cuda_available, vram_bytes).
    vram_bytes is 0 when no CUDA device is found.
    """
    try:
        import torch
        if torch.cuda.is_available():
            vram = torch.cuda.get_device_properties(0).total_memory
            return True, vram
    except Exception:
        pass
    return False, 0


# ---------------------------------------------------------------------------
# VLM model catalogue — source: docling-project.github.io/docling/usage/model_catalog
# Only models with TRANSFORMERS engine support are listed (runs on Windows/CUDA).
# Ollama/LM Studio/vLLM/MLX-only models are excluded from auto-selection.
# Order: best quality first.  min_vram_gb is a conservative peak estimate.
#
#   Preset ID        Size    Output    min_vram_gb  Notes
#   ──────────────────────────────────────────────────────────────────────
#   granite_vision   2B      markdown   8           general VLM, vision-capable
#   granite_docling  258M ⭐  DocTags    2           recommended default; full structure
#   smoldocling      256M    DocTags    2           alternative lightweight DocTags model
#
#   Excluded from auto-selection (require special engine or too large):
#   qwen             3B      markdown   —           OOMed on 11 GB in practice
#   pixtral          12B     markdown   —           ~24 GB bf16; too large
#   phi4             14B     markdown   —           ~28 GB bf16; too large
#   got_ocr          ~580M   markdown   —           transformers only, limited support
#   dolphin          ~1B     markdown   —           transformers only, limited support
#   deepseek_ocr     3B      markdown   —           Ollama/LM Studio only
#   gemma_12b/27b    12/27B  markdown   —           MLX / Mac only
# ---------------------------------------------------------------------------
_VLM_TIERS: list[tuple[float, str, str]] = [
    ( 17, "granite_vision",  "Granite-Vision-3.3-2B (markdown)"),
    ( 2, "granite_docling", "Granite-Docling-258M ⭐ (DocTags)"),
    ( 2, "smoldocling",     "SmolDocling-256M (DocTags)"),
]


def _is_oom(exc: BaseException) -> bool:
    """Return True if *exc* looks like a CUDA out-of-memory error."""
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except (ImportError, AttributeError):
        pass
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda out of memory" in msg


def _build_vlm_converter(preset: str, label: str, vram_gb: float):
    """Build a DocumentConverter using docling's VLM pipeline for *preset*."""
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.pipeline.vlm_pipeline import VlmPipeline
    from docling.datamodel.pipeline_options import VlmPipelineOptions
    import torch as _torch

    vlm_opts = VlmPipelineOptions()
    vlm_opts.vlm_options = vlm_opts.vlm_options.from_preset(preset)

    print(f"      Pipeline: VLM ({label}) on GPU "
          f"[{_torch.cuda.get_device_name(0)}, {vram_gb:.1f} GB VRAM]")

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=vlm_opts,
            )
        }
    )


def _build_cpu_converter(reason: str):
    """Build a DocumentConverter using the CPU layout+OCR pipeline."""
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    print(f"      Pipeline: layout + OCR on CPU ({reason})")

    pdf_opts = PdfPipelineOptions()
    pdf_opts.do_ocr = True
    pdf_opts.generate_picture_images = True

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)}
    )


def _select_vlm_candidates(vram_gb: float) -> list[tuple[str, str]]:
    """
    Return the ordered list of (preset_id, label) that could plausibly fit
    in *vram_gb*, best model first.  Models whose min_vram_gb exceeds the
    available VRAM are filtered out before the first attempt.
    """
    return [
        (preset, label)
        for min_vram, preset, label in _VLM_TIERS
        if vram_gb >= min_vram
    ]


def extract(
    pdf_path: Path,
    batch_size: int = 10,
    start_page_0: int = 0,
) -> tuple[str, str, list[tuple[str, bytes]]]:
    """
    Run docling on the given PDF, processing `batch_size` pages at a time.
    Processing page-by-page (batch_size=1) avoids std::bad_alloc on large PDFs.

    All pages are extracted.  Batches whose last page falls before start_page_0
    go into frontmatter_parts; all others go into content_parts.

    Returns (frontmatter_md, content_md, [(filename, image_bytes), ...]).
    """
    import io
    import re
    import tempfile
    from pypdf import PdfReader, PdfWriter

    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    print(f"\n[1/3] Extracting with docling: {pdf_path.name}")
    t0 = time.time()

    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    print(f"      {total_pages} pages — processing {batch_size} page(s) at a time …")

    # --- build initial converter with VLM fallback logic ---
    cuda_ok, vram = _detect_gpu()
    vram_gb = vram / 1024 ** 3
    candidates = _select_vlm_candidates(vram_gb) if cuda_ok else []

    def _next_converter(skip: int) -> tuple:
        """
        Try to build a VLM converter starting from candidates[skip].
        Returns (converter, skip_index) where skip_index is the index of the
        model that was successfully constructed, or (-1, cpu_converter) if all
        VLM options failed.
        """
        for i in range(skip, len(candidates)):
            preset, label = candidates[i]
            try:
                return _build_vlm_converter(preset, label, vram_gb), i
            except Exception as exc:
                if _is_oom(exc):
                    print(f"\n      OOM loading {label}, trying next model …")
                else:
                    print(f"\n      VLM unavailable ({exc}), trying next model …")
        reason = f"{vram_gb:.1f} GB VRAM" if cuda_ok else "no CUDA GPU"
        return _build_cpu_converter(reason), -1

    converter, current_idx = _next_converter(0)
    print()

    try:
        from docling.datamodel.document import ImageRefMode
        _image_mode_kwargs: dict = {"image_mode": ImageRefMode.REFERENCED}
    except ImportError:
        _image_mode_kwargs = {}

    frontmatter_parts: list[str] = []
    content_parts: list[str] = []
    all_images: list[tuple[str, bytes]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for batch_start in range(0, total_pages, batch_size):
            batch_end = min(batch_start + batch_size, total_pages)
            label = (
                f"page {batch_start + 1}"
                if batch_size == 1
                else f"pages {batch_start + 1}–{batch_end}"
            )
            print(f"      {label}/{total_pages} …", end="\r", flush=True)

            writer = PdfWriter()
            for p in range(batch_start, batch_end):
                writer.add_page(reader.pages[p])
            tmp_pdf = Path(tmp_dir) / f"batch_{batch_start:05d}.pdf"
            with open(tmp_pdf, "wb") as fh:
                writer.write(fh)

            # --- convert batch, with OOM fallback to next smaller model ---
            try:
                result = converter.convert(str(tmp_pdf))
                doc = result.document
            except Exception as exc:
                if _is_oom(exc) and current_idx >= 0:
                    try:
                        import torch as _torch
                        _torch.cuda.empty_cache()
                    except Exception:
                        pass
                    print(f"\n      OOM with {candidates[current_idx][1]}, "
                          f"switching to next model …")
                    converter, current_idx = _next_converter(current_idx + 1)
                    print()
                    try:
                        result = converter.convert(str(tmp_pdf))
                        doc = result.document
                    except Exception as retry_exc:
                        print(f"\n      Warning: {label} failed after fallback "
                              f"({retry_exc}), skipping")
                        continue
                else:
                    print(f"\n      Warning: {label} failed ({exc}), skipping")
                    continue

            # --- export markdown and collect images from this batch ---
            try:
                md = doc.export_to_markdown(**_image_mode_kwargs)
            except TypeError:
                md = doc.export_to_markdown()

            pic_to_seq: dict[int, int] = {}
            for i, pic in enumerate(doc.pictures):
                try:
                    img = pic.get_image(doc)
                except Exception:
                    img = None
                if img is None:
                    continue
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                seq = len(all_images)
                all_images.append((f"image_{seq}.png", buf.getvalue()))
                pic_to_seq[i] = seq

            pic_idx = [0]
            def _replace_placeholder(m):
                i = pic_idx[0]; pic_idx[0] += 1
                if i in pic_to_seq:
                    return f"![](assets/image_{pic_to_seq[i]}.png)"
                return "<!-- image -->"
            md = re.sub(r'<!-- image -->', _replace_placeholder, md)

            if batch_end <= start_page_0:
                frontmatter_parts.append(md)
            else:
                content_parts.append(md)

    print()
    frontmatter_md = "\n\n".join(frontmatter_parts)
    content_md = "\n\n".join(content_parts)
    elapsed = time.time() - t0
    print(f"      Done in {elapsed:.1f}s — {len(content_md):,} chars content, "
          f"{len(frontmatter_md):,} chars frontmatter, {len(all_images)} image(s)")
    return frontmatter_md, content_md, all_images


# ---------------------------------------------------------------------------
# Step 1b: cloud extraction via Mistral Pixtral  (CLOUD_MODE=1)
# ---------------------------------------------------------------------------

def _extract_figures_docling(
    pdf_path: Path,
    batch_size: int = 1,
) -> tuple[list[tuple[str, bytes]], dict[int, list[str]]]:
    """
    Run docling's CPU layout pipeline (no OCR, no VLM) to locate and crop
    figure regions, processing `batch_size` pages at a time to avoid OOM.

    Returns:
        all_images — [(filename, image_bytes), ...] in document order,
                     ready to pass to save_extraction().
        page_map   — {0-based page_idx: ["assets/image_N.png", ...]}
                     used to inject exact tags into per-page Pixtral prompts.
    """
    import io as _io
    import tempfile
    from pypdf import PdfReader, PdfWriter
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling_core.types.doc import PictureItem

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False               # skip text recognition — only need figure regions
    pipeline_options.generate_picture_images = True
    pipeline_options.images_scale = 2.0           # 144 dpi crops

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )

    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    all_images: list[tuple[str, bytes]] = []
    page_map: dict[int, list[str]] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        for batch_start in range(0, total_pages, batch_size):
            batch_end = min(batch_start + batch_size, total_pages)

            print(f"      figures: page {batch_start + 1}/{total_pages} …", end="\r", flush=True)

            writer = PdfWriter()
            for p in range(batch_start, batch_end):
                writer.add_page(reader.pages[p])
            tmp_pdf = Path(tmp_dir) / f"batch_{batch_start:05d}.pdf"
            with open(tmp_pdf, "wb") as fh:
                writer.write(fh)

            try:
                result = converter.convert(str(tmp_pdf))
                for element, _level in result.document.iterate_items():
                    if not isinstance(element, PictureItem) or not element.prov:
                        continue
                    # prov page_no is 1-indexed relative to this batch PDF
                    page_idx = batch_start + element.prov[0].page_no - 1
                    try:
                        img = element.get_image(result.document)
                        if img is None:
                            continue
                        buf = _io.BytesIO()
                        img.save(buf, format="PNG")
                        seq = len(all_images)
                        filename = f"image_{seq}.png"
                        all_images.append((filename, buf.getvalue()))
                        page_map.setdefault(page_idx, []).append(f"assets/{filename}")
                    except Exception:
                        pass
            except Exception as exc:
                print(f"\n      Warning: figure extraction pages {batch_start + 1}–{batch_end} failed ({exc}), skipping")

    print()
    return all_images, page_map


def extract_cloud(pdf_path: Path, batch_size: int = 1, start_page_0: int = 0, scale: float = 1.5) -> tuple[str, str, list[tuple[str, bytes]]]:
    """
    Two-pass cloud extraction using the Mistral OCR endpoint:

      Pass 1 — docling CPU layout pipeline extracts figure images and maps
               each figure to its page number.
      Pass 2 — For each page, mistral-ocr-latest receives the JPEG rendering
               and returns clean structured Markdown.  The OCR API uses its own
               sequential image refs (img-0.jpeg, img-1.jpeg …); these are
               replaced in-place with the actual asset paths from Pass 1.

    Fallback: if the OCR output has fewer image refs than Pass 1 found for
    that page, missing asset tags are appended at the end of the page section.
    """
    import base64
    import io
    import re

    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not api_key:
        print("  ERROR: MISTRAL_API_KEY is not set in .env — cannot use cloud mode.")
        sys.exit(1)

    model = os.environ.get("MISTRAL_MODEL", "mistral-ocr-latest").strip()

    try:
        import pypdfium2 as pdfium
    except ImportError:
        print("  ERROR: pypdfium2 not installed. Run: pip install pypdfium2")
        sys.exit(1)

    try:
        from mistralai.client import Mistral
    except ImportError:
        print("  ERROR: mistralai not installed. Run: pip install mistralai")
        sys.exit(1)

    print(f"\n[1/3] Extracting: {pdf_path.name}")
    t0 = time.time()

    # ------------------------------------------------------------------
    # Pass 1: extract figure images and build page → [asset paths] map
    # ------------------------------------------------------------------
    print("      Pass 1/2 — extracting figures with docling layout pipeline …")
    all_images, page_map = _extract_figures_docling(pdf_path, batch_size=batch_size)
    print(f"      {len(all_images)} figure(s) extracted across {len(page_map)} page(s)")

    # ------------------------------------------------------------------
    # Pass 2: OCR each page with mistral-ocr-latest.
    #         The OCR API returns its own img-N.jpeg refs; replace them
    #         with the asset paths we built in Pass 1 (page-local, in order).
    # ------------------------------------------------------------------
    client = Mistral(api_key=api_key)

    pdf_doc = pdfium.PdfDocument(str(pdf_path))
    total_pages = len(pdf_doc)
    inter_request_delay = float(os.environ.get("MISTRAL_DELAY", "0.3"))
    print(f"      Pass 2/2 — sending {total_pages} pages to {model} "
          f"(delay: {inter_request_delay:.1f}s/page) …")

    frontmatter_parts: list[str] = []
    content_parts: list[str] = []

    for page_idx in range(total_pages):
        if page_idx > 0:
            time.sleep(inter_request_delay)

        print(f"      page {page_idx + 1}/{total_pages} …", end="\r", flush=True)

        page = pdf_doc[page_idx]
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil().convert("RGB")

        # Mistral OCR hard limit is 50 MB per request (no documented pixel cap).
        # High-res scanned PDFs can render to 3000+ pixel pages even at low
        # scale, producing JPEG payloads that hit the 50 MB ceiling.
        # We target a safe ceiling of ~5 MB: a 3000×4000 JPEG at q=85 is
        # typically 3–8 MB, so we cap the longest dimension at 3000 px which
        # keeps most pages well under the limit while preserving OCR quality.
        MAX_DIM = 3000
        if max(pil_image.size) > MAX_DIM:
            from PIL import Image as _PILImage
            try:
                resample = _PILImage.Resampling.LANCZOS  # Pillow >= 9.1
            except AttributeError:
                resample = _PILImage.LANCZOS              # older Pillow
            pil_image.thumbnail((MAX_DIM, MAX_DIM), resample)

        buf = io.BytesIO()
        pil_image.save(buf, format="JPEG", quality=85)
        img_b64 = base64.b64encode(buf.getvalue()).decode()

        # Exponential backoff for rate-limit (429) responses.
        md = None
        wait = 5
        for attempt in range(6):
            try:
                response = client.ocr.process(
                    model=model,
                    document={
                        "type": "image_url",
                        "image_url": f"data:image/jpeg;base64,{img_b64}",
                    },
                )
                md = (response.pages[0].markdown if response.pages else "").strip()
                break
            except Exception as exc:
                if "429" in str(exc):
                    print(f"\n      Rate limited — waiting {wait}s before retry …")
                    time.sleep(wait)
                    wait = min(wait * 2, 120)
                else:
                    print(f"\n      Warning: page {page_idx + 1} failed ({exc}), skipping")
                    break

        if md is None:
            print(f"\n      Warning: page {page_idx + 1} skipped after retries")
            continue

        # Replace the OCR API's own img-N.* refs with our asset paths (in order).
        # Pattern matches: ![alt](img-0.jpeg), ![](img-1.png), etc.
        page_assets = page_map.get(page_idx, [])
        ref_iter = iter(page_assets)

        def _replace_ocr_ref(m: re.Match) -> str:
            asset = next(ref_iter, None)
            return f"![]({asset})" if asset else ""  # drop unmatched refs — broken links cause epubcheck RSC-007

        md = re.sub(r'!\[[^\]]*\]\(img-\d+\.[a-zA-Z]+\)', _replace_ocr_ref, md)

        # Fallback: append any asset paths the OCR didn't include a ref for.
        placed = set(re.findall(r'!\[[^\]]*\]\(([^)]+)\)', md))
        for asset_path in page_assets:
            if asset_path not in placed:
                md = md + f"\n\n![]({asset_path})"

        if page_idx < start_page_0:
            frontmatter_parts.append(md)
        else:
            content_parts.append(md)

    print()
    frontmatter_md = "\n\n".join(frontmatter_parts)
    content_md = "\n\n".join(content_parts)
    elapsed = time.time() - t0
    print(f"      Done in {elapsed:.1f}s — {len(content_md):,} chars content, "
          f"{len(frontmatter_md):,} chars frontmatter, {len(all_images)} image(s)")
    return frontmatter_md, content_md, all_images


# ---------------------------------------------------------------------------
# Step 2: save Markdown + assets
# ---------------------------------------------------------------------------

def _read_pdf_metadata(pdf_path: Path) -> dict:
    """
    Read document-info metadata embedded in the PDF file.
    Returns a dict with string values; missing fields are empty strings.
    Silently returns an empty dict if the PDF cannot be parsed.
    """
    try:
        from pypdf import PdfReader
        info = PdfReader(str(pdf_path)).metadata or {}

        def _get(key: str) -> str:
            v = info.get(key) or info.get(key.lower()) or ""
            return str(v).strip() if v else ""

        # PDF creation date format: "D:YYYYMMDDHHmmss" — extract just the year
        raw_date = _get("/CreationDate") or _get("/ModDate")
        year = ""
        if raw_date:
            import re as _re
            y = _re.search(r'D?:?(\d{4})', raw_date)
            year = y.group(1) if y else ""

        return {
            "pdf_title":    _get("/Title"),
            "pdf_author":   _get("/Author"),
            "pdf_subject":  _get("/Subject"),
            "pdf_creator":  _get("/Creator"),   # application that made it
            "pdf_year":     year,
            "pdf_lang":     _get("/Lang"),
        }
    except Exception:
        return {}


def _clean_page_artifacts(text: str) -> str:
    """
    Two-pass cleanup of PDF page number artifacts in OCR'd body text.

    Pass 1 — mark:
      Collapse standalone page-number paragraphs into a __PGBRK__ sentinel.
      Recognised formats (all must appear on their own paragraph, i.e. surrounded
      by blank lines or at document boundaries):
        [12]  (12)  -12-  —12—  –12–  Page 12  page 12  12
        Roman numerals: xiv  XIV  (xiv)  [XIV]

    Pass 2 — heal & strip:
      a) Hyphen-break:   "hyphen-\n\n__PGBRK__\n\nated" → "hyphenated"
         (strip trailing hyphen, drop sentinel, rejoin words)
      b) Soft break:     "...word\n\n__PGBRK__\n\nlowercase…" → "…word lowercase…"
         (previous para doesn't end a sentence, next starts with lowercase)
      c) Remove remaining sentinels and collapse excess blank lines.
    """
    import re

    # ------------------------------------------------------------------ #
    # Core page-number pattern                                             #
    # ------------------------------------------------------------------ #
    # Roman numeral pattern (must match at least one char via lookahead)
    _ROMAN = (
        r'(?=[MDCLXVImdclxvi])'
        r'M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})'
    )
    # One standalone page-number token on its own line.
    # Bare Roman numerals are deliberately omitted because single letters
    # like I, V, X, C are also normal words and cause false-positive drops.
    # Bracketed forms [XIV] / (xiv) are safe because they're unambiguous.
    _PN_ATOM = (
        r'(?:'
        + r'\[\d{1,4}\]'              # [12]
        + r'|\(\d{1,4}\)'             # (12)
        + r'|-\s*\d{1,4}\s*-'         # -12-
        + r'|[—–]\s*\d{1,4}\s*[—–]'  # —12—  –12–
        + r'|[Pp]age\s+\d{1,4}'       # Page 12 / page 12
        + r'|\[' + _ROMAN + r'\]'     # [XIV] / [xiv]
        + r'|\(' + _ROMAN + r'\)'     # (XIV) / (xiv)
        + r'|\d{1,4}'                 # 12  (bare digits, last resort)
        + r')'
    )

    MARK = '__PGBRK__'

    # ------------------------------------------------------------------ #
    # Pass 1 — replace standalone page-number paragraphs with sentinel   #
    # ------------------------------------------------------------------ #
    # Between two blank lines (the most common case)
    text = re.sub(
        r'(?<=\n\n)' + _PN_ATOM + r'(?=\n\n)',
        MARK,
        text,
        flags=re.IGNORECASE,
    )
    # At the very start of the document
    text = re.sub(
        r'^' + _PN_ATOM + r'\n\n',
        MARK + '\n\n',
        text,
        flags=re.IGNORECASE,
    )
    # At the very end of the document
    text = re.sub(
        r'\n\n' + _PN_ATOM + r'$',
        '\n\n' + MARK,
        text,
        flags=re.IGNORECASE,
    )

    # ------------------------------------------------------------------ #
    # Pass 1b — collapse runs of consecutive sentinels into one           #
    # e.g. __PGBRK__\n\n__PGBRK__ → __PGBRK__                            #
    # (happens when two page numbers appear in a row)                    #
    # ------------------------------------------------------------------ #
    _MRK = re.escape(MARK)
    text = re.sub(r'(' + _MRK + r'\n\n)+', MARK + '\n\n', text)

    # ------------------------------------------------------------------ #
    # Pass 2a — heal hyphenated word split across a page break            #
    # "some-\n\n__PGBRK__\n\nword" → "someword"                         #
    # ------------------------------------------------------------------ #
    text = re.sub(
        r'-\n\n' + _MRK + r'\n\n',
        '',
        text,
    )

    # ------------------------------------------------------------------ #
    # Pass 2b — heal soft sentence continuation                           #
    # Condition: previous para does NOT end with a sentence terminator,  #
    # and next para starts with a lowercase letter (or open quote).      #
    # ------------------------------------------------------------------ #
    text = re.sub(
        r'([^.!?…"\'»\n])\n\n' + _MRK + r'\n\n([a-z\'"«])',
        r'\1 \2',
        text,
    )

    # ------------------------------------------------------------------ #
    # Pass 2c — strip remaining sentinels; collapse excess blank lines   #
    # ------------------------------------------------------------------ #
    text = re.sub(re.escape(MARK), '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def save_extraction(
    frontmatter_md: str,
    content_md: str,
    images: list[tuple[str, bytes]],
    title: str = "",
    author: str = "",
    lang: str = "",
    start_page_0: int = 0,
    pdf_metadata: dict | None = None,
) -> tuple[Path, Path]:
    """
    Write frontmatter.md, content.md and assets/ to the artefacts folder.

    frontmatter.md  — OCR'd pre-chapter pages + full pandoc-compatible
                      metadata table with all detectable fields pre-filled.
    content.md      — page-number-stripped book body; fed to pandoc.

    Returns (frontmatter_path, content_path).
    """
    import re
    import datetime

    pdf_metadata = pdf_metadata or {}

    ARTEFACTS.mkdir(exist_ok=True)
    assets_dir = ARTEFACTS / "assets"
    assets_dir.mkdir(exist_ok=True)

    for filename, data in images:
        (assets_dir / filename).write_bytes(data)

    # Normalise image paths produced by docling (various styles → assets/image_N.ext)
    def _img_norm(t: str) -> str:
        return re.sub(
            r'!\[([^\]]*)\]\((?:.*/)?(image_\d+\.(?:png|jpg|jpeg|svg))\)',
            r'![\1](assets/\2)', t,
        )
    frontmatter_md = _img_norm(frontmatter_md)
    content_md     = _img_norm(content_md)

    # Strip orphan page numbers and heal cross-page sentence breaks
    content_md = _clean_page_artifacts(content_md)

    # ------------------------------------------------------------------
    # Detect metadata from frontmatter OCR text + PDF document info
    # ------------------------------------------------------------------
    search = frontmatter_md  # convenience alias

    def _detect(pattern: str, flags: int = 0) -> str:
        m = re.search(pattern, search, flags)
        return m.group(1).strip() if m else ""

    detected_isbn      = _detect(r'ISBN[:\s]*([-\d]{10,17})')
    detected_rights    = _detect(r'(©[^\n]{3,80})')
    detected_publisher = _detect(r'(?:Published by|Publisher[:\s]+)([^\n]{3,60})', re.I)
    detected_year      = (_detect(r'©\s*(\d{4})') or
                          _detect(r'\b((?:19|20)\d{2})\b') or
                          pdf_metadata.get("pdf_year", ""))
    detected_subject   = pdf_metadata.get("pdf_subject", "")
    detected_lang      = lang or pdf_metadata.get("pdf_lang", "") or "en"

    # Prefer CLI-supplied values; fall back to PDF doc info; then OCR detection
    final_title  = title  or pdf_metadata.get("pdf_title",  "") or "*(edit me)*"
    final_author = author or pdf_metadata.get("pdf_author", "") or "*(edit me)*"

    # Cover image: first extracted image is almost always the cover
    cover_candidates = sorted(assets_dir.glob("image_0.*")) if assets_dir.exists() else []
    cover_image = f"assets/{cover_candidates[0].name}" if cover_candidates else ""

    # ------------------------------------------------------------------
    # Build the pandoc-compatible metadata table
    # All fields pandoc can consume are listed; unknowns show "(edit me)"
    # ------------------------------------------------------------------
    rows = [
        ("title",              final_title,                          "Book title — required by EPUB spec"),
        ("author",             final_author,                         "Author name(s)"),
        ("date",               detected_year or "*(edit me)*",       "Publication year / date"),
        ("lang",               detected_lang,                        "BCP 47 language code (e.g. en, de, fr)"),
        ("publisher",          detected_publisher or "*(edit me)*",  "Publisher name"),
        ("rights",             detected_rights or "*(edit me)*",     "Full copyright statement"),
        ("identifier (ISBN)",  detected_isbn or "*(edit me)*",       "ISBN / DOI"),
        ("subject",            detected_subject or "*(edit me)*",    "Genre or subject category"),
        ("description",        "*(edit me)*",                        "Back-cover blurb — not auto-detectable"),
        ("cover-image",        cover_image or "*(edit me)*",         "Relative path to cover image file"),
        ("toc-title",          "Table of Contents",                  "Label shown in EPUB nav"),
        ("epub-chapter-level", "1",                                  "Heading level that splits EPUB chapters"),
    ]

    header = "| Pandoc field | Detected value | Notes |\n|---|---|---|"
    table  = header + "\n" + "\n".join(f"| `{f}` | {v} | {n} |" for f, v, n in rows)

    fm_ocr_block = frontmatter_md.strip() or "*(no frontmatter pages extracted)*"
    frontmatter_out = (
        f"{fm_ocr_block}\n\n"
        f"---\n\n"
        f"## Document Metadata\n\n"
        f"*Edit the values below and re-run pandoc to update the EPUB.*\n\n"
        f"{table}\n\n"
        f"*Pipeline info: content starts page {start_page_0 + 1} · "
        f"extracted {datetime.date.today()} · "
        f"{len(images)} image(s)*"
    )

    fm_path = ARTEFACTS / "frontmatter.md"
    fm_path.write_text(frontmatter_out, encoding="utf-8")

    ct_path = ARTEFACTS / "content.md"
    ct_path.write_text(content_md, encoding="utf-8")

    print(f"      Saved: {fm_path}")
    print(f"      Saved: {ct_path}")
    if images:
        print(f"      Saved: {assets_dir} ({len(images)} file(s))")
    return fm_path, ct_path


# ---------------------------------------------------------------------------
# Step 3: pandoc -> EPUB 3
# ---------------------------------------------------------------------------

def compile_epub(
    md_path: Path,
    title: str = "",
    author: str = "",
    lang: str = "en",
    cover_image: str = "",
) -> Path:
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
        "--metadata", f"title={title or md_path.stem}",
        "--metadata", f"lang={lang or 'en'}",
    ]
    if author:
        cmd += ["--metadata", f"author={author}"]
    if cover_image and (ARTEFACTS / cover_image).exists():
        cmd += ["--epub-cover-image", cover_image]

    try:
        result = subprocess.run(
            cmd,
            cwd=ARTEFACTS,
            capture_output=True,
            text=True,
            shell=True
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
            shell=True,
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

def _detect_pdf_type(pdf_path: Path) -> tuple[str, float, str]:
    """
    Classify the PDF as 'digital', 'ocr-scanned', or 'scanned' and return a
    recommended pypdfium2 render scale.

    Two-signal approach on a 5-page sample spread across the document:

      1. Extractable text (pypdf) — scanned pages with no text layer return
         near-zero characters.
      2. Large embedded raster images (pypdf page.images) — OCR-scanned PDFs
         have a text layer but also contain large full-page bitmap images
         (>1000×1000 px) that cause API overflow at low render scales.

    Returns (kind, recommended_scale, reason):
      'digital'     → 1.5× (≈108 DPI) — vector text renders crisply at low scale
      'ocr-scanned' → 2.0× (≈144 DPI) — text layer present but underlying
                      pages are raster; also triggers the pixel-cap in
                      extract_cloud to prevent oversized API payloads
      'scanned'     → 3.0× (≈216 DPI) — no text layer, needs higher res for OCR
    """
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        total = len(reader.pages)
        indices = [int(i * total / 5) for i in range(min(5, total))]

        total_chars = 0
        large_image_pages = 0

        for i in indices:
            page = reader.pages[i]
            total_chars += len((page.extract_text() or "").strip())
            try:
                for img in page.images:
                    if img.width > 1000 and img.height > 1000:
                        large_image_pages += 1
                        break  # one large image per page is enough
            except Exception:
                pass

        avg = total_chars / len(indices)
        large_ratio = large_image_pages / len(indices)

        if avg < 50:
            return "scanned", 3.0, (
                f"avg {avg:.0f} chars/page, no text layer → scanned"
            )
        if large_ratio >= 0.5:
            return "ocr-scanned", 2.0, (
                f"avg {avg:.0f} chars/page but "
                f"{large_image_pages}/{len(indices)} sampled pages have large "
                f"embedded images → OCR-scanned"
            )
        return "digital", 1.5, f"avg {avg:.0f} chars/page → digital"
    except Exception as exc:
        return "digital", 1.5, f"detection failed ({exc}), assuming digital"


def _auto_detect_start_page(pdf_path: Path) -> int:
    """
    Return the 0-based index of the first chapter page by reading the PDF outline.
    Falls back to 0 (no skip) if the outline is absent or unreadable.
    """
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        outline = reader.outline
        if not outline:
            return 0
        for item in outline:
            if not isinstance(item, list):
                return max(0, reader.get_destination_page_number(item))
        return 0
    except Exception:
        return 0


def _print_pdf_outline(pdf_path: Path) -> None:
    """Print the PDF's bookmark outline with page numbers as a guide for --start-page.
    Silently skips if the PDF has no outline or cannot be parsed (e.g. scanned PDFs)."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        outline = reader.outline
        if not outline:
            return

        print("      PDF outline (use as guide for --start-page):")

        def _walk(items, indent=0):
            for item in items:
                if isinstance(item, list):
                    _walk(item, indent + 1)
                else:
                    try:
                        page_num = reader.get_destination_page_number(item) + 1
                        print(f"        {'  ' * indent}p.{page_num:<4} {item.title}")
                    except Exception:
                        print(f"        {'  ' * indent}       {item.title}")

        _walk(outline)
        print()
    except Exception:
        pass  # scanned PDFs or malformed outlines — just skip silently


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PDF -> Markdown (docling) -> EPUB 3 (pandoc) baseline pipeline"
    )
    parser.add_argument("pdf", help="Path to the input PDF file")
    parser.add_argument(
        "--batch-size", type=int, default=5, metavar="N",
        help="Pages per docling batch (default: 5). Use 1 if you hit memory errors in local mode.",
    )
    parser.add_argument(
        "--start-page", type=int, default=None, metavar="N",
        help="First content page, 1-indexed. Default: auto-detect from PDF outline.",
    )
    parser.add_argument(
        "--title", type=str, default="", metavar="TEXT",
        help="EPUB title metadata (default: PDF filename stem).",
    )
    parser.add_argument(
        "--author", type=str, default="", metavar="TEXT",
        help="EPUB author metadata (optional).",
    )
    parser.add_argument(
        "--lang", type=str, default="", metavar="CODE",
        help="BCP 47 language code (e.g. en, de, fr). Default: auto-detect from PDF, else 'en'.",
    )
    parser.add_argument(
        "--scale", type=float, default=None, metavar="N",
        help="pypdfium2 render scale for cloud mode (default: auto — 1.5 for digital, 3.0 for scanned).",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf).resolve()

    if not pdf_path.exists():
        print(f"ERROR: File not found: {pdf_path}")
        sys.exit(1)

    if pdf_path.suffix.lower() != ".pdf":
        print(f"ERROR: Expected a .pdf file, got: {pdf_path.suffix}")
        sys.exit(1)

    # Auto-detect chapter start from PDF outline when --start-page is not given
    if args.start_page is None:
        start_page_0 = _auto_detect_start_page(pdf_path)
        start_source = f"auto-detected (page {start_page_0 + 1})"
    else:
        start_page_0 = max(0, args.start_page - 1)
        start_source = f"page {args.start_page} (manual)"

    cloud_mode = os.environ.get("CLOUD_MODE", "0").strip() == "1"
    mode_label = f"cloud (Mistral {os.environ.get('MISTRAL_MODEL', 'mistral-ocr-latest')})" if cloud_mode else "local (docling VLM)"
    title = args.title or pdf_path.stem

    # Detect digital vs scanned and choose render scale accordingly
    pdf_kind, auto_scale, kind_reason = _detect_pdf_type(pdf_path)
    render_scale = args.scale if args.scale is not None else auto_scale
    scale_source = "manual" if args.scale is not None else "auto-detected"

    print("=" * 60)
    print(f"  PDF-2-EPUB-84 — Baseline Pipeline")
    print(f"  Input:  {pdf_path.name}")
    print(f"  Type:   {pdf_kind} ({kind_reason})")
    print(f"  Mode:   {mode_label}")
    if cloud_mode:
        print(f"  Scale:  {render_scale}× ({scale_source})")
    print(f"  Start:  {start_source}")
    print(f"  Title:  {title}")
    if args.author:
        print(f"  Author: {args.author}")
    print(f"  Output: {ARTEFACTS.resolve()}")
    print("=" * 60)

    _print_pdf_outline(pdf_path)
    pdf_metadata = _read_pdf_metadata(pdf_path)

    # Clear previous artefacts so we start clean
    if ARTEFACTS.exists():
        shutil.rmtree(ARTEFACTS)

    # Run the pipeline
    if cloud_mode:
        frontmatter_md, content_md, images = extract_cloud(pdf_path, batch_size=args.batch_size, start_page_0=start_page_0, scale=render_scale)
    else:
        frontmatter_md, content_md, images = extract(pdf_path, batch_size=args.batch_size, start_page_0=start_page_0)

    fm_path, ct_path = save_extraction(
        frontmatter_md, content_md, images,
        title=title, author=args.author, lang=args.lang,
        start_page_0=start_page_0, pdf_metadata=pdf_metadata,
    )

    # Resolve detected cover image and lang for pandoc
    detected_lang  = args.lang or pdf_metadata.get("pdf_lang", "") or "en"
    cover_candidates = sorted((ARTEFACTS / "assets").glob("image_0.*")) if (ARTEFACTS / "assets").exists() else []
    detected_cover = f"assets/{cover_candidates[0].name}" if cover_candidates else ""

    epub_path = compile_epub(ct_path, title=title, author=args.author,
                             lang=detected_lang, cover_image=detected_cover)
    valid     = validate_epub(epub_path)

    print("\n" + "=" * 60)
    print(f"  frontmatter.md : {fm_path}")
    print(f"  content.md     : {ct_path}")
    print(f"  output.epub    : {epub_path}")
    print(f"  epubcheck      : {'✓ valid' if valid else '✗ see epubcheck.txt'}")
    print("=" * 60)

    if not valid:
        sys.exit(1)


if __name__ == "__main__":
    main()
