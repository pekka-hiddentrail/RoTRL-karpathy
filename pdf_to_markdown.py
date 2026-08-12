#!/usr/bin/env python3
"""
pdf_to_markdown: convert PDFs into chunked markdown + deduped images for wiki_ingest.

Raw PDFs in source_dir are left untouched. For each PDF, this writes:

    out_dir/<pdf-stem>/00-pXXX-pYYY.md, 01-pXXX-pYYY.md, ...
    out_dir/<pdf-stem>/assets/*.png

Chunking (rather than one giant .md per PDF) matters because wiki_ingest.py
caps how much of a single file it sends to the model per call - a 100-page
sourcebook needs to become many reasonably-sized files, not one.

Image extraction is deduped by content hash and filtered by page-reuse count:
scanned/laid-out PDFs are full of repeated decorative art (borders, page
backgrounds) that would otherwise get saved once per page it appears on.

Usage:
    python pdf_to_markdown.py ./source --out-dir ./source_md
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

import pymupdf4llm

PAGES_PER_CHUNK = 4
MAX_DECORATIVE_REUSE = 2  # image seen on more than this many pages -> treated as decorative, dropped


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "untitled"


def convert_pdf(pdf_path, out_dir, pages_per_chunk):
    # pymupdf4llm's image-writing path breaks on spaces/punctuation (it sanitizes
    # the markdown reference but reuses that same string as the real save path),
    # so the output directory name has to be filesystem-safe.
    pdf_out_dir = out_dir / slugify(pdf_path.stem)
    assets_dir = pdf_out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    pages = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=True,
        write_images=True,
        image_path=str(assets_dir),
        show_progress=False,
    )

    drop_decorative_images(assets_dir, pages)

    for start in range(0, len(pages), pages_per_chunk):
        group = pages[start : start + pages_per_chunk]
        first_page = group[0]["metadata"]["page_number"]
        last_page = group[-1]["metadata"]["page_number"]
        chunk_path = pdf_out_dir / f"{start // pages_per_chunk:02d}-p{first_page}-p{last_page}.md"
        body = "\n\n---\n\n".join(page["text"] for page in group)
        chunk_path.write_text(
            f"<!-- source: {pdf_path.name}, pages {first_page}-{last_page} -->\n\n{body}\n",
            encoding="utf-8",
        )

    return pdf_out_dir


def drop_decorative_images(assets_dir, pages):
    """Remove images that recur across many pages (borders/backgrounds), not real art."""
    paths = list(assets_dir.glob("*"))
    hash_to_paths = {}
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_to_paths.setdefault(digest, []).append(path)

    decorative_names = set()
    for digest, group in hash_to_paths.items():
        if len(group) > MAX_DECORATIVE_REUSE:
            for path in group:
                path.unlink()
                decorative_names.add(path.name)

    if not decorative_names:
        return
    image_ref = re.compile(r"!\[\]\([^)]*(" + "|".join(re.escape(n) for n in decorative_names) + r")\)\n?")
    for page in pages:
        page["text"] = image_ref.sub("", page["text"])


def needs_conversion(pdf_path, pdf_out_dir):
    if not pdf_out_dir.exists():
        return True
    existing = list(pdf_out_dir.glob("*.md"))
    if not existing:
        return True
    newest_output = max(p.stat().st_mtime for p in existing)
    return pdf_path.stat().st_mtime > newest_output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_dir", type=Path, help="directory of PDFs to convert")
    parser.add_argument("--out-dir", type=Path, default=Path("source_md"), help="output directory (default: ./source_md)")
    parser.add_argument("--pages-per-chunk", type=int, default=PAGES_PER_CHUNK)
    args = parser.parse_args()

    if not args.source_dir.is_dir():
        sys.exit(f"not a directory: {args.source_dir}")

    pdfs = sorted(args.source_dir.rglob("*.pdf"))
    if not pdfs:
        sys.exit(f"no PDFs found under {args.source_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for pdf_path in pdfs:
        pdf_out_dir = args.out_dir / slugify(pdf_path.stem)
        if not needs_conversion(pdf_path, pdf_out_dir):
            print(f"up to date, skipping: {pdf_path}")
            continue
        print(f"converting: {pdf_path}")
        convert_pdf(pdf_path, args.out_dir, args.pages_per_chunk)


if __name__ == "__main__":
    main()
