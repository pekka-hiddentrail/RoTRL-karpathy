#!/usr/bin/env python3
"""
extract_assets: convert PDFs, pictures, docx, and text/markdown files into
chunked markdown + deduped images for wiki_ingest.

Raw source files are left untouched. Output lands in two shared, flat
buckets (not one folder per source), disambiguated by filename:

    out_dir/md/<slug>_pXXX-pYYY.md
    out_dir/images/<slug>_pXXX_NN.png

Supported source types, all handled in one pass over source_dir:
    .pdf                 - text + embedded images, column-aware
    .jpg/.png/.gif/etc.  - the picture itself (filtered/flattened like any
                            other extracted image), no text of its own
    .docx                - paragraph text (headings mapped to #/##/...) plus
                            embedded images
    .txt/.md             - passed through (chunked if large), no images

Image extraction and markdown generation are two independent steps, run in
that order:

    1. images  - extract embedded/standalone images, drop ones below a
                 minimum size, flatten transparency onto white instead of
                 leaving whatever filler color hid behind the mask, and
                 collapse near-duplicates (borders, backgrounds, nametags,
                 the same illustration cropped differently) down to the
                 largest copy
    2. markdown - extract text and chunk it; a page only gets ![](...)
                  placeholders for images that actually exist in
                  out_dir/images/ for that page - if the images step wasn't
                  run, markdown comes out with no image references at all.

Run with no --mode flag and you'll be prompted to choose:
    1) markdown only
    2) images + markdown

Chunking (rather than one giant .md per source) matters because wiki_ingest.py
caps how much of a single file it sends to the model per call - a 100-page
sourcebook needs to become many reasonably-sized files, not one. PDFs chunk
by page; docx/txt/md sources chunk by character count instead, since they
have no inherent pagination.

A source file that fails to extract is copied into out_dir/skipped/ (the
original in source_dir is left alone) and the run continues with the rest.

Usage:
    python extract_assets.py ./source --out-dir ./assets
    python extract_assets.py ./source --mode both   # skip the prompt
"""
import argparse
import io
import re
import shutil
import sys
import tempfile
from pathlib import Path

import docx
import fitz
import pymupdf4llm
from PIL import Image

PAGES_PER_CHUNK = 4
MAX_DECORATIVE_REUSE = 2  # the exact same embedded image object seen on more pages than this -> page chrome, dropped entirely
HASH_SIZE = 8  # 8x8 per channel
SIMILARITY_THRESHOLD = 20  # max Hamming distance (out of 192 bits: 8x8 x R,G,B) to count as "the same picture"
MIN_IMAGE_DIMENSION = 200  # px; smaller on either side is almost always a thumbnail/icon/border, not real art
TEXTURE_STD_MAX = 35  # low pixel variance => looks like a flat/noisy background texture, not detailed art
TEXTURE_COLOR_TOLERANCE = 14  # max per-channel mean difference to call two textures "the same" despite cropping/panning
TEXT_CHUNK_MAX_CHARS = 20000  # docx/txt/md have no inherent pagination - chunk by character count instead

PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
DOCX_EXTENSIONS = {".docx"}
TEXT_EXTENSIONS = {".txt", ".md"}
SUPPORTED_EXTENSIONS = PDF_EXTENSIONS | IMAGE_EXTENSIONS | DOCX_EXTENSIONS | TEXT_EXTENSIONS


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "untitled"


def source_slug(path):
    """Slug from the full filename, extension included - two source files that
    only differ by extension (e.g. Kobolds.docx and Kobolds.jpg) must not
    collide onto the same output filenames."""
    return slugify(path.name)


# ---------------------------------------------------------------------------
# Image similarity/quality - shared by every source type that yields images
# ---------------------------------------------------------------------------


def average_hash(image_path):
    """Per-channel average hash - grayscale-only would miss color differences
    between images that share the same brightness pattern (e.g. a red vs. a
    blue illustration with similar composition)."""
    img = Image.open(image_path).convert("RGB").resize((HASH_SIZE, HASH_SIZE), Image.LANCZOS)
    data = img.tobytes()
    bits = []
    for channel in (data[0::3], data[1::3], data[2::3]):
        avg = sum(channel) / len(channel)
        bits.extend("1" if p > avg else "0" for p in channel)
    return int("".join(bits), 2)


def hamming_distance(a, b):
    return bin(a ^ b).count("1")


def color_signature(image_path):
    """Coarse color signature: mean per channel + overall stddev. Robust to
    cropping/panning in a way the spatial hash is not - two crops of the same
    background texture share a color signature even when panned differently,
    while two distinct illustrations essentially never do."""
    img = Image.open(image_path).convert("RGB").resize((64, 64), Image.LANCZOS)
    data = img.tobytes()
    channels = (data[0::3], data[1::3], data[2::3])
    means = tuple(sum(c) / len(c) for c in channels)
    variance = sum(sum((p - m) ** 2 for p in c) for c, m in zip(channels, means)) / (3 * len(channels[0]))
    return means, variance**0.5


def looks_like_same_texture(sig_a, sig_b):
    (means_a, std_a), (means_b, std_b) = sig_a, sig_b
    if std_a > TEXTURE_STD_MAX or std_b > TEXTURE_STD_MAX:
        return False  # at least one looks like detailed art, not a flat background
    return all(abs(a - b) <= TEXTURE_COLOR_TOLERANCE for a, b in zip(means_a, means_b))


def looks_like_background(image_path):
    """Low color variance, on its own, is already a strong signal for "flat
    scanned paper/parchment", regardless of whether a duplicate exists -
    real art (even a map) reads with much higher variance than any texture."""
    _, std = color_signature(image_path)
    return std <= TEXTURE_STD_MAX


def find_duplicates_to_drop(image_paths):
    """Group images that are the same picture - byte-identical, near-identical,
    or the same background texture cropped/panned differently - and keep only
    the largest (by pixel area) in each group; the rest are redundant."""
    hashes = {path: average_hash(path) for path in image_paths}
    signatures = {path: color_signature(path) for path in image_paths}

    def same_picture(a, b):
        if hamming_distance(hashes[a], hashes[b]) <= SIMILARITY_THRESHOLD:
            return True
        return looks_like_same_texture(signatures[a], signatures[b])

    groups, assigned = [], set()
    for path in image_paths:
        if path in assigned:
            continue
        group = [path]
        assigned.add(path)
        for other in image_paths:
            if other not in assigned and same_picture(path, other):
                group.append(other)
                assigned.add(other)
        groups.append(group)

    to_drop = set()
    for group in groups:
        if len(group) < 2:
            continue
        largest = max(group, key=lambda p: Image.open(p).size[0] * Image.open(p).size[1])
        to_drop.update(p for p in group if p != largest)
    return to_drop


def composite_onto_white(doc, xref, info):
    """PDF "cutout" character art is usually a base image plus a separate soft
    mask (alpha channel) for transparency. extract_image() only returns the
    opaque base layer - the pixels the mask would normally hide are often
    filled with black in that base layer, which is what shows through once
    the mask is dropped. Actually apply the mask and composite onto white,
    instead of leaving whatever filler color the base layer happened to use."""
    smask_xref = info.get("smask")
    if not smask_xref:
        return info["image"], info["ext"]

    base = Image.open(io.BytesIO(info["image"])).convert("RGBA")
    mask = Image.open(io.BytesIO(doc.extract_image(smask_xref)["image"])).convert("L")
    if mask.size != base.size:
        mask = mask.resize(base.size, Image.LANCZOS)
    base.putalpha(mask)

    white_bg = Image.new("RGB", base.size, (255, 255, 255))
    white_bg.paste(base, mask=base.split()[-1])
    buf = io.BytesIO()
    white_bg.save(buf, format="PNG")
    return buf.getvalue(), "png"


def flatten_alpha_to_white(image_bytes, ext):
    """Standalone pictures and docx-embedded images carry their own alpha
    channel directly (unlike a PDF's separate soft-mask object) - still worth
    flattening onto white for the same reason: whatever's behind a transparent
    "cutout" region is often not white, and shouldn't show through."""
    img = Image.open(io.BytesIO(image_bytes))
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    if not has_alpha:
        return image_bytes, ext

    img = img.convert("RGBA")
    white_bg = Image.new("RGB", img.size, (255, 255, 255))
    white_bg.paste(img, mask=img.split()[-1])
    buf = io.BytesIO()
    white_bg.save(buf, format="PNG")
    return buf.getvalue(), "png"


# ---------------------------------------------------------------------------
# Markdown text cleanup - shared by every source type
# ---------------------------------------------------------------------------

STRUCTURAL_BLOCK = re.compile(r"^(#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>|```|!\[|<!--|-{3,}$|\*{3,}$)")
SENTENCE_END = re.compile(r"[.!?:;)\"'”’]\s*$")


def fix_broken_paragraphs(text):
    """pymupdf4llm sometimes misreads a mid-sentence line wrap as a paragraph
    break. Rejoin a paragraph into the previous one when the previous one
    doesn't end like a finished sentence and the next one continues in
    lowercase - but never across headings/lists/tables/images."""
    paragraphs = text.split("\n\n")
    merged = []
    for para in paragraphs:
        prev = merged[-1] if merged else ""
        if (
            prev.strip()
            and para.strip()
            and not STRUCTURAL_BLOCK.match(prev.strip())
            and not STRUCTURAL_BLOCK.match(para.strip())
            and not SENTENCE_END.search(prev)
            and para.lstrip()[0].islower()
        ):
            merged[-1] = prev.rstrip() + " " + para.lstrip()
        else:
            merged.append(para)
    return "\n\n".join(merged)


PAGE_NUMBER_ONLY = re.compile(r"^\*\*\d{1,4}\*\*$")


def strip_page_number_artifacts(text):
    """Printed page-number footers show up as their own isolated bold-number
    paragraph (e.g. "**25**") - not real content, just page furniture."""
    paragraphs = [p for p in text.split("\n\n") if not PAGE_NUMBER_ONLY.match(p.strip())]
    return "\n\n".join(paragraphs)


def clean_markdown(text):
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)  # any other raw HTML tags - markdown-only output
    text = re.sub(r"\n{3,}", "\n\n", text)  # cap consecutive line breaks at 2
    text = fix_broken_paragraphs(text)
    text = strip_page_number_artifacts(text)
    return text


def chunk_paragraphs(paragraphs, max_chars):
    """Group a list of paragraph strings into pseudo-pages, each roughly
    <= max_chars, without splitting a paragraph apart."""
    pages, current, current_len = [], [], 0
    for para in paragraphs:
        if current and current_len + len(para) > max_chars:
            pages.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(para)
        current_len += len(para) + 2
    if current:
        pages.append("\n\n".join(current))
    return pages or [""]


def write_markdown_chunks(md_dir, slug, source_name, pages, pages_per_chunk):
    """pages: list of {"text", "page_number"}. Groups pages_per_chunk at a
    time and writes each group to its own file, named by page range."""
    for start in range(0, len(pages), pages_per_chunk):
        group = pages[start : start + pages_per_chunk]
        first_page, last_page = group[0]["page_number"], group[-1]["page_number"]
        suffix = f"p{first_page}" if first_page == last_page else f"p{first_page}-p{last_page}"
        chunk_path = md_dir / f"{slug}_{suffix}.md"
        body = "\n\n---\n\n".join(page["text"] for page in group)
        content = re.sub(r"\n{3,}", "\n\n", f"<!-- source: {source_name} -->\n\n{body}\n")
        chunk_path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


def extract_images_from_pdf(pdf_path, images_dir, staging_dir):
    """Pull embedded images out of the PDF, drop tiny/decorative/duplicate
    ones, and save the rest as <slug>_p<page>_<NN>.ext.

    Uses pymupdf directly rather than pymupdf4llm's own write_images: that
    layout engine's picture-detection heuristic only ever stages a handful of
    small fragments and skips large full-page illustrations entirely -
    page.get_images() reliably sees every embedded image."""
    slug = source_slug(pdf_path)
    staging_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    xref_pages, xref_path, seen = {}, {}, set()
    for page in doc:
        for img in page.get_images():
            xref = img[0]
            if xref in xref_path:
                xref_pages[xref].add(page.number + 1)
                continue
            if xref in seen:
                continue  # already rejected below (too small)
            seen.add(xref)
            info = doc.extract_image(xref)
            if info["width"] < MIN_IMAGE_DIMENSION or info["height"] < MIN_IMAGE_DIMENSION:
                continue  # thumbnail/icon/border, not real art
            image_bytes, ext = composite_onto_white(doc, xref, info)
            path = staging_dir / f"{xref}.{ext}"
            path.write_bytes(image_bytes)
            xref_path[xref] = path
            xref_pages[xref] = {page.number + 1}
    doc.close()

    # the same exact image (xref) reused across many pages is a border/background,
    # not unique content - drop it outright rather than perceptual-hashing it
    survivors = {xref: path for xref, path in xref_path.items() if len(xref_pages[xref]) <= MAX_DECORATIVE_REUSE}
    for xref in set(xref_path) - set(survivors):
        xref_path[xref].unlink()

    # flat/textured backgrounds (scroll art, parchment) - drop regardless of duplication
    background_xrefs = {xref for xref, path in survivors.items() if looks_like_background(path)}
    for xref in background_xrefs:
        survivors.pop(xref).unlink()

    # near-duplicates among the survivors (e.g. the same illustration cropped/resized
    # differently) - keep just the largest of each
    duplicates_to_drop = find_duplicates_to_drop(list(survivors.values()))

    page_counters = {}
    for xref, path in survivors.items():
        if path in duplicates_to_drop:
            path.unlink()
            continue
        for page_number in sorted(xref_pages[xref]):
            page_counters[page_number] = page_counters.get(page_number, 0) + 1
            new_name = f"{slug}_p{page_number:03d}_{page_counters[page_number]:02d}{path.suffix}"
            shutil.copy(str(path), str(images_dir / new_name))
        path.unlink()
    staging_dir.rmdir()


MIN_COLUMN_GAP = 8  # pt; text bands with a gutter at least this wide count as separate columns
MAX_COLUMN_BLOCK_WIDTH_FRACTION = 0.55  # blocks wider than this (relative to page width) are headers/full-width, not column content, and would blur band detection
MIN_COLUMN_WIDTH = 60  # pt; a detected band narrower than this isn't a real column
MIN_COLUMN_Y_OVERLAP = 100  # pt; bands must co-occur vertically by at least this much to count as side-by-side columns


def detect_columns(page):
    """Return a list of (x0, x1) crop boundaries if the page has a genuine
    multi-column layout, else None.

    pymupdf4llm's own layout engine can interleave text from adjacent columns
    on pages with a sidebar box or 3-column layout - see the module docstring.
    Physically cropping to one column at a time and extracting each separately
    avoids that regardless of what's wrong with its column-detection heuristic."""
    page_width = page.rect.width
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    narrow = sorted((b[0], b[2], b[1], b[3]) for b in blocks if (b[2] - b[0]) < MAX_COLUMN_BLOCK_WIDTH_FRACTION * page_width)
    if not narrow:
        return None

    bands = [list(narrow[0])]  # [x0, x1, y0, y1]
    for x0, x1, y0, y1 in narrow[1:]:
        if x0 - bands[-1][1] <= MIN_COLUMN_GAP:
            bands[-1][1] = max(bands[-1][1], x1)
            bands[-1][2] = min(bands[-1][2], y0)
            bands[-1][3] = max(bands[-1][3], y1)
        else:
            bands.append([x0, x1, y0, y1])
    bands = [b for b in bands if b[1] - b[0] >= MIN_COLUMN_WIDTH]
    if len(bands) < 2:
        return None

    # require genuine side-by-side content: a narrow but merely-centered single
    # column (a credits list, a title) next to an unrelated footer note in a
    # page corner would otherwise get misread as two columns - real columns
    # co-occur vertically for a substantial stretch, footers/titles don't
    def y_overlap(a, b):
        return max(0, min(a[3], b[3]) - max(a[2], b[2]))

    if not any(y_overlap(bands[i], bands[j]) >= MIN_COLUMN_Y_OVERLAP for i in range(len(bands)) for j in range(i + 1, len(bands))):
        return None

    # crop at the midpoint between bands, so nothing sitting in a gutter is dropped
    boundaries = [0.0] + [(bands[i][1] + bands[i + 1][0]) / 2 for i in range(len(bands) - 1)] + [page_width]
    return list(zip(boundaries[:-1], boundaries[1:]))


def extract_multicolumn_page(doc, page_index, columns, tmp_dir):
    """Re-extract one page column by column, concatenated left to right."""
    page = doc[page_index]
    parts = []
    for i, (x0, x1) in enumerate(columns):
        column_doc = fitz.open()
        column_page = column_doc.new_page(width=x1 - x0, height=page.rect.height)
        column_page.show_pdf_page(column_page.rect, doc, page_index, clip=fitz.Rect(x0, 0, x1, page.rect.height))
        column_path = tmp_dir / f"col{i}.pdf"
        column_doc.save(str(column_path))
        column_doc.close()
        parts.append(pymupdf4llm.to_markdown(str(column_path), show_progress=False))
    return "\n\n".join(parts)


def extract_markdown_from_pdf(pdf_path, md_dir, images_dir, pages_per_chunk, include_images):
    """Extract page text and chunk it. Only reference images that already
    exist in images_dir for a given page - never invents a placeholder."""
    slug = source_slug(pdf_path)
    raw_pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True, show_progress=False)

    doc = fitz.open(str(pdf_path))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for raw_page in raw_pages:
            page_index = raw_page["metadata"]["page_number"] - 1
            columns = detect_columns(doc[page_index])
            if columns:
                raw_page["text"] = extract_multicolumn_page(doc, page_index, columns, tmp_dir)
    doc.close()

    pages = []
    for raw_page in raw_pages:
        page_number = raw_page["metadata"]["page_number"]
        text = raw_page["text"]
        if include_images:
            images = sorted(images_dir.glob(f"{slug}_p{page_number:03d}_*"))
            if images:
                text += "\n\n" + "\n".join(f"![](../images/{image.name})" for image in images)
        pages.append({"text": clean_markdown(text), "page_number": page_number})

    write_markdown_chunks(md_dir, slug, pdf_path.name, pages, pages_per_chunk)


# ---------------------------------------------------------------------------
# Standalone pictures
# ---------------------------------------------------------------------------


def extract_picture(picture_path, images_dir):
    """A picture placed directly in source_dir goes through the same quality
    filters as one embedded in a PDF: dropped if it's tiny or looks like a
    flat background texture, transparency flattened onto white."""
    slug = source_slug(picture_path)
    image_bytes, ext = flatten_alpha_to_white(picture_path.read_bytes(), picture_path.suffix.lstrip(".").lower())
    with Image.open(io.BytesIO(image_bytes)) as img:
        width, height = img.size
    if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
        return
    dest = images_dir / f"{slug}_p001_01.{ext}"
    dest.write_bytes(image_bytes)
    if looks_like_background(dest):
        dest.unlink()


def extract_markdown_from_picture(picture_path, md_dir, images_dir):
    """A picture has no text of its own - the whole "page" is just whatever
    survived the images step for it, if that step ran at all."""
    slug = source_slug(picture_path)
    images = sorted(images_dir.glob(f"{slug}_p001_*"))
    if not images:
        return  # images step wasn't run, or this picture got filtered out
    body = "\n".join(f"![](../images/{image.name})" for image in images)
    write_markdown_chunks(md_dir, slug, picture_path.name, [{"text": body, "page_number": 1}], pages_per_chunk=1)


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

HEADING_STYLE_LEVEL = re.compile(r"^Heading (\d)$")


def docx_paragraphs(document):
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        match = HEADING_STYLE_LEVEL.match(para.style.name or "")
        yield f"{'#' * min(int(match.group(1)), 6)} {text}" if match else text


def docx_images(document):
    """Yield (raw_bytes, ext) for every embedded image, in relationship order."""
    for rel in document.part.rels.values():
        if "image" in rel.reltype and not rel.is_external:
            yield rel.target_part.blob, Path(rel.target_ref).suffix.lstrip(".").lower()


def extract_images_from_docx(docx_path, images_dir, staging_dir):
    slug = source_slug(docx_path)
    staging_dir.mkdir(parents=True, exist_ok=True)
    document = docx.Document(str(docx_path))

    staged = []
    for i, (blob, ext) in enumerate(docx_images(document)):
        image_bytes, ext = flatten_alpha_to_white(blob, ext)
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
        if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
            continue
        path = staging_dir / f"{i}.{ext}"
        path.write_bytes(image_bytes)
        staged.append(path)

    for path in [p for p in staged if looks_like_background(p)]:
        staged.remove(path)
        path.unlink()

    duplicates_to_drop = find_duplicates_to_drop(staged)
    counter = 0
    for path in staged:
        if path in duplicates_to_drop:
            path.unlink()
            continue
        counter += 1
        shutil.copy(str(path), str(images_dir / f"{slug}_p001_{counter:02d}{path.suffix}"))
        path.unlink()
    staging_dir.rmdir()


def extract_markdown_from_docx(docx_path, md_dir, images_dir, pages_per_chunk, include_images):
    """docx has no inherent pagination - the whole document is chunked by
    character count instead, and any embedded images are attached to the
    first chunk (we don't track which paragraph an image originally sat near)."""
    slug = source_slug(docx_path)
    document = docx.Document(str(docx_path))
    page_texts = chunk_paragraphs(list(docx_paragraphs(document)), TEXT_CHUNK_MAX_CHARS)
    pages = [{"text": text, "page_number": i + 1} for i, text in enumerate(page_texts)]

    if include_images:
        images = sorted(images_dir.glob(f"{slug}_p001_*"))
        if images:
            pages[0]["text"] += "\n\n" + "\n".join(f"![](../images/{image.name})" for image in images)

    for page in pages:
        page["text"] = clean_markdown(page["text"])

    write_markdown_chunks(md_dir, slug, docx_path.name, pages, pages_per_chunk)


# ---------------------------------------------------------------------------
# Plain text / markdown
# ---------------------------------------------------------------------------


def extract_markdown_from_text(text_path, md_dir, pages_per_chunk):
    """.txt and .md both pass through as-is - chunked by character count if
    large, cleaned the same way as everything else, no images involved."""
    slug = source_slug(text_path)
    raw = text_path.read_text(encoding="utf-8", errors="ignore")
    page_texts = chunk_paragraphs(raw.split("\n\n"), TEXT_CHUNK_MAX_CHARS)
    pages = [{"text": clean_markdown(text), "page_number": i + 1} for i, text in enumerate(page_texts)]
    write_markdown_chunks(md_dir, slug, text_path.name, pages, pages_per_chunk)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def up_to_date(source_path, out_glob):
    existing = list(out_glob)
    if not existing:
        return False
    newest_output = max(p.stat().st_mtime for p in existing)
    return source_path.stat().st_mtime <= newest_output


def choose_mode(explicit_mode):
    if explicit_mode:
        return explicit_mode
    print("Select mode:")
    print("  1) markdown only (no images)")
    print("  2) images + markdown (with image placeholders)")
    return "both" if input("Choice [1/2]: ").strip() == "2" else "md"


def process_source(source_path, md_dir, images_dir, staging_root, pages_per_chunk, mode):
    slug = source_slug(source_path)
    ext = source_path.suffix.lower()

    if mode == "both" and ext in PDF_EXTENSIONS | IMAGE_EXTENSIONS | DOCX_EXTENSIONS:
        if up_to_date(source_path, images_dir.glob(f"{slug}_p*")):
            print(f"  images up to date, skipping: {source_path}")
        else:
            print(f"  extracting images: {source_path}")
            if ext in PDF_EXTENSIONS:
                extract_images_from_pdf(source_path, images_dir, staging_root / slug)
            elif ext in IMAGE_EXTENSIONS:
                extract_picture(source_path, images_dir)
            elif ext in DOCX_EXTENSIONS:
                extract_images_from_docx(source_path, images_dir, staging_root / slug)

    if up_to_date(source_path, md_dir.glob(f"{slug}_p*.md")):
        print(f"  markdown up to date, skipping: {source_path}")
        return
    print(f"  extracting markdown: {source_path}")
    if ext in PDF_EXTENSIONS:
        extract_markdown_from_pdf(source_path, md_dir, images_dir, pages_per_chunk, include_images=(mode == "both"))
    elif ext in IMAGE_EXTENSIONS:
        extract_markdown_from_picture(source_path, md_dir, images_dir)
    elif ext in DOCX_EXTENSIONS:
        extract_markdown_from_docx(source_path, md_dir, images_dir, pages_per_chunk, include_images=(mode == "both"))
    elif ext in TEXT_EXTENSIONS:
        extract_markdown_from_text(source_path, md_dir, pages_per_chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_dir", type=Path, help="directory of source files to convert")
    parser.add_argument("--out-dir", type=Path, default=Path("assets"), help="output directory (default: ./assets)")
    parser.add_argument("--pages-per-chunk", type=int, default=PAGES_PER_CHUNK)
    parser.add_argument(
        "--mode",
        choices=["md", "both"],
        default=None,
        help="'md' (markdown only) or 'both' (images + markdown); omit to be prompted",
    )
    args = parser.parse_args()

    if not args.source_dir.is_dir():
        sys.exit(f"not a directory: {args.source_dir}")

    sources = sorted(p for p in args.source_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not sources:
        sys.exit(f"no supported source files found under {args.source_dir}")

    mode = choose_mode(args.mode)
    md_dir = args.out_dir / "md"
    images_dir = args.out_dir / "images"
    staging_root = args.out_dir / ".staging"
    skipped_dir = args.out_dir / "skipped"
    md_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    for source_path in sources:
        print(f"{source_path}:")
        try:
            process_source(source_path, md_dir, images_dir, staging_root, args.pages_per_chunk, mode)
        except Exception as e:
            print(f"  FAILED to extract ({e}) - copying to {skipped_dir}")
            skipped_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(str(source_path), str(skipped_dir / source_path.name))

    shutil.rmtree(staging_root, ignore_errors=True)


if __name__ == "__main__":
    main()
