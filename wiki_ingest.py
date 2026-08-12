#!/usr/bin/env python3
"""
karpathy-wiki-ingest: point at a directory of files, get back a linked wiki.

For each source file, two LLM calls build the wiki incrementally:
  1. analyze  - extract entities/concepts, note links to what's already there
  2. generate - write (or update) the actual wiki pages, given that analysis

Everything deterministic (the index, the log) is computed in code, not by
the model - the model only does the part that actually requires judgment.

Usage:
    export ANTHROPIC_API_KEY=...
    python wiki_ingest.py ./my_docs --wiki-dir ./wiki
"""
import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import anthropic

DEFAULT_MODEL = "claude-sonnet-5"
DEFAULT_EXTENSIONS = {".md", ".txt", ".py", ".js", ".ts", ".rst", ".org"}
MAX_CHARS = 20000  # per-file content sent to the model

ANALYZE_TOOL = {
    "name": "record_analysis",
    "description": "Record the analysis of a source document before writing wiki pages.",
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "2-4 sentence summary of the source."},
            "entities": {
                "type": "array",
                "description": "People, organizations, products, or other named things worth their own page.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["name", "description"],
                },
            },
            "concepts": {
                "type": "array",
                "description": "Theories, methods, or techniques worth their own page.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["name", "description"],
                },
            },
            "related_existing_pages": {
                "type": "array",
                "description": "Titles of existing wiki pages (from the index provided) that this source relates to or contradicts.",
                "items": {"type": "string"},
            },
            "review_notes": {
                "type": "string",
                "description": "Anything ambiguous or contradictory that needs human review. Empty string if none.",
            },
        },
        "required": ["summary", "entities", "concepts", "related_existing_pages", "review_notes"],
    },
}

GENERATE_TOOL = {
    "name": "record_pages",
    "description": "Record the wiki page content to write for this source.",
    "input_schema": {
        "type": "object",
        "properties": {
            "source_page": {
                "type": "string",
                "description": "Markdown body (no frontmatter) summarizing this source file, with [[wikilink]] references to entity/concept pages.",
            },
            "entity_pages": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "content": {
                            "type": "string",
                            "description": "Full markdown body for this entity page. If an existing version was provided, this replaces it - merge in the new information rather than dropping what was there.",
                        },
                    },
                    "required": ["title", "content"],
                },
            },
            "concept_pages": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["title", "content"],
                },
            },
        },
        "required": ["source_page", "entity_pages", "concept_pages"],
    },
}


def slugify(title):
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "untitled"


def call_tool(client, model, system, user_content, tool):
    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=system,
        tools=[tool],
        tool_choice={"type": "tool", "name": tool["name"]},
        messages=[{"role": "user", "content": user_content}],
    )
    for block in response.content:
        if block.type == "tool_use":
            return block.input
    raise RuntimeError(f"model did not call {tool['name']}")


def load_existing_pages(wiki_dir):
    """slug -> {title, type, path, body} for every page currently in the wiki."""
    pages = {}
    for type_name in ("entities", "concepts", "sources"):
        type_dir = wiki_dir / type_name
        if not type_dir.exists():
            continue
        for path in type_dir.glob("*.md"):
            text = path.read_text(encoding="utf-8")
            title, body = split_frontmatter(text)
            pages[path.stem] = {"title": title, "type": type_name, "path": path, "body": body}
    return pages


def split_frontmatter(text):
    """Return (title, body) - title pulled out of the frontmatter block."""
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    if not match:
        return "", text
    front, body = match.group(1), match.group(2)
    title_match = re.search(r"^title:\s*(.+)$", front, re.MULTILINE)
    return (title_match.group(1).strip() if title_match else ""), body.lstrip("\n")


def write_page(wiki_dir, type_name, title, body, sources):
    slug = slugify(title)
    type_dir = wiki_dir / type_name
    type_dir.mkdir(parents=True, exist_ok=True)
    path = type_dir / f"{slug}.md"
    frontmatter = (
        f"---\n"
        f"type: {type_name.rstrip('s')}\n"
        f"title: {title}\n"
        f"sources: {', '.join(sources)}\n"
        f"updated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
        f"---\n\n"
    )
    path.write_text(frontmatter + body.strip() + "\n", encoding="utf-8")
    return slug


def rebuild_index(wiki_dir):
    lines = ["# Index\n"]
    for type_name in ("sources", "entities", "concepts"):
        type_dir = wiki_dir / type_name
        if not type_dir.exists():
            continue
        paths = sorted(type_dir.glob("*.md"))
        if not paths:
            continue
        lines.append(f"\n## {type_name.capitalize()}\n")
        for path in paths:
            title, _ = split_frontmatter(path.read_text(encoding="utf-8"))
            lines.append(f"- [[{title or path.stem}]]")
    (wiki_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_log(wiki_dir, entries):
    log_path = wiki_dir / "log.md"
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [f"\n## {stamp}\n"] + [f"- {entry}" for entry in entries]
    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def build_index_summary(pages):
    if not pages:
        return "(wiki is currently empty)"
    return "\n".join(f"- [{p['type']}] {p['title']}" for p in pages.values())


def ingest_file(client, model, path, wiki_dir):
    text = path.read_text(encoding="utf-8", errors="ignore")[:MAX_CHARS]
    pages = load_existing_pages(wiki_dir)
    index_summary = build_index_summary(pages)

    analysis = call_tool(
        client,
        model,
        system="You analyze source documents for a personal knowledge wiki. Be concise and concrete.",
        user_content=(
            f"Existing wiki pages:\n{index_summary}\n\n"
            f"Source file: {path.name}\n---\n{text}\n---\n\n"
            "Extract entities, concepts, and note any relation to existing pages."
        ),
        tool=ANALYZE_TOOL,
    )

    existing_context = []
    for kind, items in (("entities", analysis["entities"]), ("concepts", analysis["concepts"])):
        for item in items:
            slug = slugify(item["name"])
            existing = pages.get(slug)
            if existing:
                existing_context.append(
                    f"[existing {kind[:-1]} page \"{existing['title']}\"]:\n{existing['body']}"
                )

    generation = call_tool(
        client,
        model,
        system="You write markdown wiki pages. Use [[Title]] wikilinks to cross-reference other pages. Be concise.",
        user_content=(
            f"Source file: {path.name}\n"
            f"Analysis summary: {analysis['summary']}\n"
            f"Entities to write/update: {[e['name'] for e in analysis['entities']]}\n"
            f"Concepts to write/update: {[c['name'] for c in analysis['concepts']]}\n"
            f"Related existing pages: {analysis['related_existing_pages']}\n\n"
            + ("\n\n".join(existing_context) + "\n\n" if existing_context else "")
            + "Write the source summary page and any entity/concept pages (merging with existing content shown above where applicable)."
        ),
        tool=GENERATE_TOOL,
    )

    source_slug = write_page(wiki_dir, "sources", path.name, generation["source_page"], [str(path)])
    log_entries = [f"processed `{path}` -> sources/{source_slug}.md"]
    for entity in generation["entity_pages"]:
        slug = write_page(wiki_dir, "entities", entity["title"], entity["content"], [str(path)])
        log_entries.append(f"entities/{slug}.md updated from `{path}`")
    for concept in generation["concept_pages"]:
        slug = write_page(wiki_dir, "concepts", concept["title"], concept["content"], [str(path)])
        log_entries.append(f"concepts/{slug}.md updated from `{path}`")
    if analysis["review_notes"]:
        log_entries.append(f"REVIEW: {analysis['review_notes']}")
    return log_entries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_dir", type=Path, help="directory of files to ingest")
    parser.add_argument("--wiki-dir", type=Path, default=Path("wiki"), help="output wiki directory (default: ./wiki)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model to use (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--ext",
        default=",".join(sorted(DEFAULT_EXTENSIONS)),
        help="comma-separated file extensions to ingest",
    )
    args = parser.parse_args()

    if not args.source_dir.is_dir():
        sys.exit(f"not a directory: {args.source_dir}")

    extensions = {e if e.startswith(".") else f".{e}" for e in args.ext.split(",")}
    files = sorted(p for p in args.source_dir.rglob("*") if p.is_file() and p.suffix in extensions)
    if not files:
        sys.exit(f"no files with extensions {sorted(extensions)} found under {args.source_dir}")

    client = anthropic.Anthropic()
    args.wiki_dir.mkdir(parents=True, exist_ok=True)

    all_log_entries = []
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path}")
        try:
            all_log_entries.extend(ingest_file(client, args.model, path, args.wiki_dir))
        except Exception as e:
            print(f"  failed: {e}", file=sys.stderr)
            all_log_entries.append(f"FAILED `{path}`: {e}")

    rebuild_index(args.wiki_dir)
    append_log(args.wiki_dir, all_log_entries)
    print(f"done - wiki written to {args.wiki_dir}")


if __name__ == "__main__":
    main()
