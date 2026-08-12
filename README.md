# wiki_ingest

A minimal, single-file take on [llm_wiki](https://github.com/nashsu/llm_wiki): point it at a
directory of files and it builds an interlinked markdown wiki, one page per entity/concept,
with cross-references and a source page per input file.

Two LLM calls per source file:

1. **analyze** - extract entities/concepts, flag relations to what's already in the wiki
2. **generate** - write (or merge into) the actual markdown pages

Everything else - the index, the log, page overwrite/merge bookkeeping - is done in plain
Python, not by the model.

## Usage

```
pip install -r requirements.txt

# optional: convert PDFs in ./source into markdown + images first
python pdf_asset_extraction.py ./source --out-dir ./assets
# no --mode given -> prompted to choose:
#   1) markdown only
#   2) images + markdown
# or skip the prompt: --mode md | --mode both

export ANTHROPIC_API_KEY=...
python wiki_ingest.py ./assets/md --wiki-dir ./wiki
```

Re-running over the same directory updates existing pages in place rather than duplicating them
(matched by slugified title). Re-running `pdf_asset_extraction.py` skips a PDF's images/markdown that
are already newer than the source file.

### Two independent steps

`pdf_asset_extraction.py` treats image extraction and markdown generation as separate steps, run in
that order:

1. **images** - pull embedded images out of the PDF directly via `pymupdf` (not
   `pymupdf4llm`'s own picture-detection, which misses large full-page illustrations),
   drop anything under 200px on either side (thumbnails/icons/borders), then collapse
   near-duplicates - the same illustration or background texture cropped/panned/resized
   differently - down to just the largest copy. Two independent similarity checks feed
   this: a spatial perceptual hash for near-identical framing, and a color-signature
   check (mean + variance per channel) that catches textures cropped/panned differently,
   which defeats the spatial hash. "Cutout" character art with a transparency soft mask
   is composited onto white (rather than leaving whatever filler color - often black -
   the opaque base layer used underneath the mask). Survivors land in `assets/images/`.
2. **markdown** - extract page text and chunk it. A page only gets an `![]()` placeholder for
   images that actually exist in `assets/images/` for that page. If the images step wasn't run,
   the markdown comes out with no image references at all - it never invents a placeholder for
   an image that isn't there. Also rejoins mid-sentence line breaks that `pymupdf4llm` sometimes
   misreads as paragraph breaks (see `fix_broken_paragraphs`), and re-extracts multi-column pages
   one column at a time when `pymupdf4llm`'s own layout engine would otherwise interleave text
   from adjacent columns (see `detect_columns`).

`--mode md` skips step 1 entirely. `--mode both` runs both, in order.

## Output layout

```
source/*.pdf          # raw PDFs, untouched
assets/
  md/<slug>_pXX-pYY.md      # chunked markdown, one PDF's pages split across several files
  images/<slug>_pXXX_NN.png # extracted images, decorative repeats filtered out
wiki/
  index.md          # deterministically regenerated every run
  log.md            # append-only run history
  sources/*.md      # one page per ingested file
  entities/*.md      # people, orgs, products, ...
  concepts/*.md      # theories, methods, techniques
```

Each wiki page has YAML frontmatter (`type`, `title`, `sources`, `updated`) and uses `[[Title]]`
wikilinks (Obsidian-compatible) to cross-reference other pages.

## Tests

```
python tests/test_pdf_asset_extraction.py
```

Builds a small synthetic PDF on the fly (via `pymupdf`, no fixture files needed) covering: slugify,
HTML-stripping/blank-line collapsing, mid-sentence paragraph-break repair, the minimum-size filter,
the perceptual and color-signature image-dedup logic, the mode prompt, and an end-to-end run of
both modes including idempotent re-runs.

## Options

`pdf_asset_extraction.py`

| flag | default | meaning |
|---|---|---|
| `--out-dir` | `assets` | output directory (gets `md/` and `images/` subfolders) |
| `--pages-per-chunk` | `4` | PDF pages per output markdown file |
| `--mode` | *(prompts)* | `md` (markdown only) or `both` (images + markdown) |

`wiki_ingest.py`

| flag | default | meaning |
|---|---|---|
| `--wiki-dir` | `wiki` | output directory |
| `--model` | `claude-sonnet-5` | Claude model to use |
| `--ext` | `.md,.txt,.py,.js,.ts,.rst,.org` | comma-separated extensions to ingest |
