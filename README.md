# wiki_ingest

A minimal, single-file take on [llm_wiki](https://github.com/nashsu/llm_wiki): point it at a
directory of files and it builds an interlinked markdown wiki, one page per entity/concept,
with cross-references and a source page per input file.

Two LLM calls per source file:

1. **analyze** - extract in-world entities/concepts (never the real-world publisher, credited
   writers/artists, or product-line/catalog metadata - that's filtered out, not wiki content)
   and resolve each one against the wiki's existing page titles. If something already has a
   page - even under a slightly different name or spelling - the model must reuse that exact
   existing title, so it merges instead of drifting into a duplicate page.
2. **generate** - write (or merge into) the actual markdown pages, guided by a lightweight
   style guide that scales page depth to how much the source actually supports (a one-line
   mention stays a sentence; a recurring major character gets a full page) rather than padding
   every page out to the same fixed template.

Everything else - the index (entities/concepts grouped by category; source pages are tracked
but not listed there), the log (records whether an entity was newly created or merged into an
existing page), broken-wikilink and title-collision detection, and page overwrite/merge
bookkeeping - is done in plain Python, not by the model.

## Usage

```
pip install -r requirements.txt

# optional: convert everything in ./source into markdown + images first
python extract_assets.py ./source --out-dir ./assets
# no --mode given -> prompted to choose:
#   1) markdown only
#   2) images + markdown
# or skip the prompt: --mode md | --mode both

export ANTHROPIC_API_KEY=...
python wiki_ingest.py ./assets/md --wiki-dir ./wiki
```

Re-running over the same directory updates existing pages in place rather than duplicating them
(matched by exact title). Re-running `extract_assets.py` skips a source's images/markdown that
are already newer than the source file itself.

### Source types

`extract_assets.py` handles a directory containing any mix of these in one pass:

| type | text | images |
|---|---|---|
| `.pdf` | per-page, column-aware | embedded images extracted |
| `.jpg`/`.png`/... | none | the picture itself |
| `.docx` | paragraphs, `Heading N` styles mapped to `#`/`##`/... | embedded images extracted |
| `.txt` / `.md` | passed through as-is | none |

A file that fails to extract is copied into `assets/skipped/` (the original in `source/` is left
alone) and the run continues with everything else.

### Two independent steps

Image extraction and markdown generation are separate steps, run in that order:

1. **images** - pull out embedded/standalone images (for PDFs, directly via `pymupdf`, not
   `pymupdf4llm`'s own picture-detection, which misses large full-page illustrations), drop
   anything under 200px on either side (thumbnails/icons/borders), flatten transparency onto
   white (a "cutout" image's masked-out pixels are often filled with black otherwise), then
   collapse near-duplicates - the same illustration or background texture cropped/panned/resized
   differently - down to just the largest copy. Two independent similarity checks feed this: a
   spatial perceptual hash for near-identical framing, and a color-signature check (mean +
   variance per channel) that catches textures cropped/panned differently, which defeats the
   spatial hash. Survivors land in `assets/images/`.
2. **markdown** - extract text and chunk it. A page only gets an `![]()` placeholder for images
   that actually exist in `assets/images/` for that page. If the images step wasn't run, the
   markdown comes out with no image references at all - it never invents a placeholder for an
   image that isn't there. For PDFs, this also rejoins mid-sentence line breaks that
   `pymupdf4llm` sometimes misreads as paragraph breaks (see `fix_broken_paragraphs`), and
   re-extracts multi-column pages one column at a time when `pymupdf4llm`'s own layout engine
   would otherwise interleave text from adjacent columns (see `detect_columns`).

`--mode md` skips step 1 entirely. `--mode both` runs both, in order.

## Output layout

```
source/               # raw source files, untouched (pdf/pictures/docx/txt/md)
assets/
  md/<slug>_pXX-pYY.md      # chunked markdown - PDFs chunk by page, docx/txt/md by character count
  images/<slug>_pXXX_NN.png # extracted images, decorative/duplicate ones filtered out
  skipped/               # sources that failed to extract, copied here for inspection
wiki/
  index.md          # deterministically regenerated every run - entities/concepts grouped by category
  log.md            # append-only run history (created vs merged, broken links)
  sources/*.md      # one page per ingested file - not listed on index.md, kept for provenance/dedup
  entities/*.md      # people, places, creatures, items, orgs, ... - see category below
  concepts/*.md      # setting-level lore, rules mechanics, in-world theories/legends
```

Each wiki page has YAML frontmatter (`type`, `title`, `sources` - every source file that's
contributed to the page, accumulated across merges rather than overwritten - `updated`, and -
for entities - `category`, a free-text classification like `npc`, `location`, or `item` that the
model assigns and the index groups by) and uses `[[Title]]` wikilinks (Obsidian-compatible) to
cross-reference other pages. Source pages get a `category` too - the source book/document they
came from, read from the `<!-- source: ... -->` comment `extract_assets.py` stamps on each
chunk - and a readable title instead of the cryptic chunk filename, though (unlike
entities/concepts) they aren't surfaced on `index.md` at all - the index maps the wiki's actual
content, not its ingestion history. Files are named after their literal title (e.g. `Boss
Teedum.md`), not a slug - Obsidian resolves `[[wikilinks]]` against the filename itself, and a
slug's hyphens aren't the spaces they replaced, so `[[Boss Teedum]]` would otherwise never find
`boss-teedum.md`.

Page length and structure scale to how much the source material actually supports - a
one-line mention gets a sentence, a recurring major character gets a full multi-section page -
rather than every page being padded out to the same fixed template. Real-world publishing/legal
content in the source - the Open Game License text, writer/artist/editor credits, the publisher
name, product-line/catalog identifiers - is filtered out at the analyze step and never becomes
an entity, concept, or part of a page's content.

After each run, every `[[Title]]` reference is checked against actual page titles; anything that
doesn't resolve is logged in `log.md` as `BROKEN LINK` rather than silently left dangling or
auto-stubbed. The same pass also checks for the same title existing under more than one page
type (entity vs. concept, say) - a silent collision that would otherwise leave one page
invisible to the index and to every future merge - and logs it as a `NOTE`.

## Tests

```
python tests/test_extract_assets.py
python tests/test_wiki_ingest.py
```

`test_extract_assets.py` builds small synthetic fixtures on the fly (via `pymupdf`/`python-docx`,
no external fixture files needed) covering: slugify/source-slug collision-safety,
HTML-stripping/blank-line collapsing, mid-sentence paragraph-break repair, the minimum-size
filter, transparency flattening, the perceptual and color-signature image-dedup logic,
multi-column detection, the mode prompt, each source type (PDF/picture/docx/txt/md), the
skipped-on-failure behavior, and end-to-end runs including idempotent re-runs.

`test_wiki_ingest.py` monkeypatches the two LLM calls to canned responses (no API key needed)
and covers the entire deterministic path: frontmatter round-tripping, category-grouped index
output, broken-link detection, and dedup bookkeeping - including the exact "same entity, reused
existing title" merge scenario the analyze step is meant to produce. It cannot verify real model
behavior (does the model actually reuse exact titles reliably in practice?) - no
`ANTHROPIC_API_KEY` has been available in this project's dev environment to run that check.

## Options

`extract_assets.py`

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
