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
export ANTHROPIC_API_KEY=...
python wiki_ingest.py ./my_docs --wiki-dir ./wiki
```

Re-running over the same directory updates existing pages in place rather than duplicating them
(matched by slugified title).

## Output layout

```
wiki/
  index.md          # deterministically regenerated every run
  log.md            # append-only run history
  sources/*.md      # one page per ingested file
  entities/*.md      # people, orgs, products, ...
  concepts/*.md      # theories, methods, techniques
```

Each page has YAML frontmatter (`type`, `title`, `sources`, `updated`) and uses `[[Title]]`
wikilinks (Obsidian-compatible) to cross-reference other pages.

## Options

| flag | default | meaning |
|---|---|---|
| `--wiki-dir` | `wiki` | output directory |
| `--model` | `claude-sonnet-5` | Claude model to use |
| `--ext` | `.md,.txt,.py,.js,.ts,.rst,.org` | comma-separated extensions to ingest |
