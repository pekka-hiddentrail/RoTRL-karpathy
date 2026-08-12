#!/usr/bin/env python3
"""
pdf_asset_extraction: convert PDFs into chunked markdown + deduped images for wiki_ingest.

Raw PDFs in source_dir are left untouched. Output lands in two shared, flat
buckets (not one folder per PDF), disambiguated by filename:

    out_dir/md/<pdf-slug>_pXXX-pYYY.md
    out_dir/images/<pdf-slug>_pXXX_NN.png

Image extraction and markdown generation are two independent steps, run in
that order:

    1. images  - extract embedded images, drop ones below a minimum size, and
                 collapse near-duplicates (borders, backgrounds, nametags, the
                 same illustration cropped differently) down to the largest copy
    2. markdown - extract page text and chunk it; a page only gets
                  ![](...) placeholders for images that actually exist in
                  out_dir/images/ for that page - if the image step wasn't
                  run, markdown comes out with no image references at all.

Run with no --mode flag and you'll be prompted to choose:
    1) markdown only
    2) images + markdown

Chunking (rather than one giant .md per PDF) matters because wiki_ingest.py
caps how much of a single file it sends to the model per call - a 100-page
sourcebook needs to become many reasonably-sized files, not one.

Usage:
    python pdf_asset_extraction.py ./source --out-dir ./assets
    python pdf_asset_extraction.py ./source --mode both   # skip the prompt
"""
import argparse
import io
import re
import shutil
import sys
import tempfile
from pathlib import Path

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


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "untitled"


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


def extract_images(pdf_path, images_dir, staging_dir):
    """Step 1: pull embedded images out of the PDF, drop tiny/decorative/duplicate
    ones, and save the rest as out_dir/images/<slug>_p<page>_<NN>.ext - independent
    of markdown.

    Uses pymupdf directly rather than pymupdf4llm's own write_images: that layout
    engine's picture-detection heuristic only ever stages a handful of small
    fragments and skips large full-page illustrations entirely - page.get_images()
    reliably sees every embedded image."""
    slug = slugify(pdf_path.stem)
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


def extract_markdown(pdf_path, md_dir, images_dir, pages_per_chunk, include_images):
    """Step 2: extract page text and chunk it. Only reference images that already
    exist in images_dir for a given page - never invents a placeholder."""
    slug = slugify(pdf_path.stem)
    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True, show_progress=False)

    doc = fitz.open(str(pdf_path))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for page in pages:
            page_index = page["metadata"]["page_number"] - 1
            columns = detect_columns(doc[page_index])
            if columns:
                page["text"] = extract_multicolumn_page(doc, page_index, columns, tmp_dir)
    doc.close()

    for page in pages:
        text = page["text"]
        if include_images:
            page_number = page["metadata"]["page_number"]
            images = sorted(images_dir.glob(f"{slug}_p{page_number:03d}_*"))
            if images:
                text += "\n\n" + "\n".join(f"![](../images/{image.name})" for image in images)
        page["text"] = clean_markdown(text)

    for start in range(0, len(pages), pages_per_chunk):
        group = pages[start : start + pages_per_chunk]
        first_page = group[0]["metadata"]["page_number"]
        last_page = group[-1]["metadata"]["page_number"]
        chunk_path = md_dir / f"{slug}_p{first_page}-p{last_page}.md"
        body = "\n\n---\n\n".join(page["text"] for page in group)
        content = re.sub(r"\n{3,}", "\n\n", f"<!-- source: {pdf_path.name}, pages {first_page}-{last_page} -->\n\n{body}\n")
        chunk_path.write_text(content, encoding="utf-8")


def up_to_date(pdf_path, out_glob):
    existing = list(out_glob)
    if not existing:
        return False
    newest_output = max(p.stat().st_mtime for p in existing)
    return pdf_path.stat().st_mtime <= newest_output


def choose_mode(explicit_mode):
    if explicit_mode:
        return explicit_mode
    print("Select mode:")
    print("  1) markdown only (no images)")
    print("  2) images + markdown (with image placeholders)")
    return "both" if input("Choice [1/2]: ").strip() == "2" else "md"


def process_pdf(pdf_path, md_dir, images_dir, staging_root, pages_per_chunk, mode):
    slug = slugify(pdf_path.stem)

    if mode == "both":
        if up_to_date(pdf_path, images_dir.glob(f"{slug}_p*")):
            print(f"  images up to date, skipping: {pdf_path}")
        else:
            print(f"  extracting images: {pdf_path}")
            extract_images(pdf_path, images_dir, staging_root / slug)

    if up_to_date(pdf_path, md_dir.glob(f"{slug}_p*.md")):
        print(f"  markdown up to date, skipping: {pdf_path}")
        return
    print(f"  extracting markdown: {pdf_path}")
    extract_markdown(pdf_path, md_dir, images_dir, pages_per_chunk, include_images=(mode == "both"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_dir", type=Path, help="directory of PDFs to convert")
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

    pdfs = sorted(args.source_dir.rglob("*.pdf"))
    if not pdfs:
        sys.exit(f"no PDFs found under {args.source_dir}")

    mode = choose_mode(args.mode)
    md_dir = args.out_dir / "md"
    images_dir = args.out_dir / "images"
    staging_root = args.out_dir / ".staging"
    md_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    for pdf_path in pdfs:
        print(f"{pdf_path}:")
        process_pdf(pdf_path, md_dir, images_dir, staging_root, args.pages_per_chunk, mode)

    shutil.rmtree(staging_root, ignore_errors=True)


if __name__ == "__main__":
    main()
