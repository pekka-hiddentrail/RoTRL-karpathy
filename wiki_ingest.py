#!/usr/bin/env python3
"""
karpathy-wiki-ingest: point at a directory of files, get back a linked wiki.

For each source file, two LLM calls build the wiki incrementally:
  1. analyze  - extract entities/concepts, resolve them against existing pages
                (reusing an exact existing title when something already has a
                page, instead of drifting to a slightly different name), and
                note links to what's already there
  2. generate - write (or update) the actual wiki pages, given that analysis

Everything deterministic (the index, the log, dedup bookkeeping, broken-link
checking) is computed in code, not by the model - the model only does the
part that actually requires judgment.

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
MAX_CHARS = 100000  # per-file content sent to the model

STYLE_GUIDE = """Suggested section headings by category - use judgment, skip whatever doesn't apply:
- npc / person: Overview, Notable Facts, Relationships
- location: Overview, Notable Features, Inhabitants
- creature / monster: Overview, Abilities, Habitat
- item: Overview, Powers, History
- organization / faction: Overview, Goals, Notable Members
- concept: Overview, Details
Cross-reference other pages with inline [[wikilinks]] in prose - never a separate "See Also" list."""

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
                        "name": {
                            "type": "string",
                            "description": (
                                "If this entity already has a page in the wiki - even under a slightly "
                                "different name, spelling, or title - this MUST be that page's exact "
                                "existing title, verbatim, so it merges instead of duplicating. "
                                "Otherwise, a new title."
                            ),
                        },
                        "description": {"type": "string"},
                        "category": {
                            "type": "string",
                            "description": (
                                "A short free-text classification, e.g. 'npc', 'location', 'creature', "
                                "'item', 'organization', 'person', 'event'. Reuse a category already "
                                "used elsewhere in the wiki when this entity fits it."
                            ),
                        },
                        "is_existing": {
                            "type": "boolean",
                            "description": "True if this entity already has a page in the wiki (name above is that page's exact existing title).",
                        },
                    },
                    "required": ["name", "description", "category", "is_existing"],
                },
            },
            "concepts": {
                "type": "array",
                "description": "Theories, methods, or techniques worth their own page.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": (
                                "If this concept already has a page in the wiki - even under a slightly "
                                "different name or title - this MUST be that page's exact existing "
                                "title, verbatim. Otherwise, a new title."
                            ),
                        },
                        "description": {"type": "string"},
                        "is_existing": {
                            "type": "boolean",
                            "description": "True if this concept already has a page in the wiki (name above is that page's exact existing title).",
                        },
                    },
                    "required": ["name", "description", "is_existing"],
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


def safe_filename(title):
    """Obsidian resolves [[wikilinks]] by matching them against note filenames
    directly (case-insensitively) - not the frontmatter title. A slug (lower-
    case, hyphens instead of spaces) breaks that for any multi-word title:
    [[Boss Teedum]] won't find "boss-teedum.md" - a hyphen isn't the space it
    replaced, even though the matching is otherwise case-insensitive. Name
    files after the literal title instead, stripping only characters that are
    actually illegal in filenames."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip().rstrip(".")
    return name or "untitled"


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


def analyze_source(client, model, path, text, index_summary):
    return call_tool(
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


def generate_pages(client, model, path, analysis, existing_context):
    return call_tool(
        client,
        model,
        system=f"You write markdown wiki pages. Use [[Title]] wikilinks to cross-reference other pages. Be concise.\n\n{STYLE_GUIDE}",
        user_content=(
            f"Source file: {path.name}\n"
            f"Analysis summary: {analysis.get('summary', '')}\n"
            f"Entities to write/update: {[e.get('name') for e in analysis.get('entities', [])]}\n"
            f"Concepts to write/update: {[c.get('name') for c in analysis.get('concepts', [])]}\n"
            f"Related existing pages: {analysis.get('related_existing_pages', [])}\n\n"
            + ("\n\n".join(existing_context) + "\n\n" if existing_context else "")
            + "Write the source summary page and any entity/concept pages (merging with existing content shown above where applicable)."
        ),
        tool=GENERATE_TOOL,
    )


def parse_frontmatter(text):
    """Return (fields_dict, body) - every key: value line in the frontmatter block."""
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    if not match:
        return {}, text
    front, body = match.group(1), match.group(2)
    fields = {}
    for line in front.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()
    return fields, body.lstrip("\n")


def load_existing_pages(wiki_dir):
    """title -> {title, type, category, path, body} for every page currently in
    the wiki. Keyed by title, not filename - analyze_source is instructed to
    reuse an existing page's exact title verbatim for a match, so title is
    the natural (and only reliable) lookup key."""
    pages = {}
    for type_name in ("entities", "concepts", "sources"):
        type_dir = wiki_dir / type_name
        if not type_dir.exists():
            continue
        for path in type_dir.glob("*.md"):
            fields, body = parse_frontmatter(path.read_text(encoding="utf-8"))
            title = fields.get("title") or path.stem
            pages[title] = {
                "title": title,
                "type": type_name,
                "category": fields.get("category", ""),
                "path": path,
                "body": body,
            }
    return pages


TYPE_SINGULAR = {"sources": "source", "entities": "entity", "concepts": "concept"}


def write_page(wiki_dir, type_name, title, body, sources, category=None):
    filename = safe_filename(title)
    type_dir = wiki_dir / type_name
    type_dir.mkdir(parents=True, exist_ok=True)
    path = type_dir / f"{filename}.md"
    frontmatter = f"---\ntype: {TYPE_SINGULAR.get(type_name, type_name)}\ntitle: {title}\n"
    if category:
        frontmatter += f"category: {category}\n"
    frontmatter += (
        f"sources: {', '.join(sources)}\n"
        f"updated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
        f"---\n\n"
    )
    path.write_text(frontmatter + body.strip() + "\n", encoding="utf-8")
    return filename


def rebuild_index(wiki_dir):
    pages = load_existing_pages(wiki_dir)
    lines = ["# Index\n"]

    def section(title, items):
        lines.append(f"\n## {title}\n")
        for p in sorted(items, key=lambda p: p["title"] or p["path"].stem):
            lines.append(f"- [[{p['title'] or p['path'].stem}]]")

    sources = [p for p in pages.values() if p["type"] == "sources"]
    if sources:
        section("Sources", sources)

    entities = [p for p in pages.values() if p["type"] == "entities"]
    if entities:
        lines.append("\n## Entities\n")
        by_category = {}
        for p in entities:
            by_category.setdefault(p["category"] or "uncategorized", []).append(p)
        for category in sorted(by_category):
            lines.append(f"\n### {category.title()}\n")
            for p in sorted(by_category[category], key=lambda p: p["title"] or p["path"].stem):
                lines.append(f"- [[{p['title'] or p['path'].stem}]]")

    concepts = [p for p in pages.values() if p["type"] == "concepts"]
    if concepts:
        section("Concepts", concepts)

    (wiki_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


WIKILINK = re.compile(r"\[\[([^\]|#]+)")


def find_broken_links(wiki_dir):
    """[[Title]] references that don't match any existing page title - visibility
    only, logged for a human to fix; never auto-creates a stub page for them."""
    pages = load_existing_pages(wiki_dir)
    titles = {p["title"] for p in pages.values() if p["title"]}
    broken = set()
    for p in pages.values():
        for match in WIKILINK.finditer(p["body"]):
            target = match.group(1).strip()
            if target and target not in titles:
                broken.add(f"{p['type']}/{p['path'].stem}.md -> [[{target}]]")
    return sorted(broken)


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
    """A model tool-call response can omit an array field entirely instead of
    returning an empty list when it has nothing to report for it - despite
    that field being marked required in the tool schema. Every read from
    `analysis`/`generation` below uses .get() with a sensible default so one
    file's incomplete response can't crash the whole run; anywhere that
    happens is still surfaced as a NOTE in the log, not silently swallowed."""
    text = path.read_text(encoding="utf-8", errors="ignore")[:MAX_CHARS]
    pages = load_existing_pages(wiki_dir)
    index_summary = build_index_summary(pages)

    analysis = analyze_source(client, model, path, text, index_summary)
    entities = [e for e in analysis.get("entities", []) if e.get("name")]
    concepts = [c for c in analysis.get("concepts", []) if c.get("name")]

    existing_context = []
    for kind, items in (("entities", entities), ("concepts", concepts)):
        for item in items:
            existing = pages.get(item["name"])
            if existing:
                existing_context.append(
                    f"[existing {kind[:-1]} page \"{existing['title']}\"]:\n{existing['body']}"
                )

    generation = generate_pages(client, model, path, analysis, existing_context)

    category_by_name = {e["name"]: e.get("category") for e in entities}
    is_existing_by_name = {item["name"]: item.get("is_existing", False) for item in entities + concepts}

    source_filename = write_page(wiki_dir, "sources", path.stem, generation.get("source_page", ""), [str(path)])
    log_entries = [f"processed `{path}` -> sources/{source_filename}.md"]

    omitted = [f for f in ("source_page", "entity_pages", "concept_pages") if f not in generation]
    if omitted:
        log_entries.append(f"NOTE: model response for `{path}` omitted {', '.join(omitted)} - treated as empty")

    for entity in generation.get("entity_pages", []):
        if not entity.get("title") or not entity.get("content"):
            log_entries.append(f"NOTE: skipped a malformed entity_pages entry from `{path}`: {entity!r}")
            continue
        filename = write_page(
            wiki_dir, "entities", entity["title"], entity["content"], [str(path)],
            category=category_by_name.get(entity["title"]),
        )
        verb = "merged into" if is_existing_by_name.get(entity["title"]) else "created"
        log_entries.append(f"{verb} entities/{filename}.md from `{path}`")
    for concept in generation.get("concept_pages", []):
        if not concept.get("title") or not concept.get("content"):
            log_entries.append(f"NOTE: skipped a malformed concept_pages entry from `{path}`: {concept!r}")
            continue
        filename = write_page(wiki_dir, "concepts", concept["title"], concept["content"], [str(path)])
        verb = "merged into" if is_existing_by_name.get(concept["title"]) else "created"
        log_entries.append(f"{verb} concepts/{filename}.md from `{path}`")
    if analysis.get("review_notes"):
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

    client = anthropic.Anthropic(max_retries=6)  # a large batch can hit a sustained overload window that outlasts the SDK's default of 2 retries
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
    all_log_entries.extend(f"BROKEN LINK: {entry}" for entry in find_broken_links(args.wiki_dir))
    append_log(args.wiki_dir, all_log_entries)
    print(f"done - wiki written to {args.wiki_dir}")


if __name__ == "__main__":
    main()
