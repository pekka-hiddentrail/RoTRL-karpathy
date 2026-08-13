#!/usr/bin/env python3
"""
Tests for wiki_ingest.py. Run with:  python tests/test_wiki_ingest.py

The two LLM calls (analyze_source, generate_pages) are monkeypatched to canned
responses throughout - no ANTHROPIC_API_KEY is needed, and none has ever been
available in this project's dev environment. This covers the entire
deterministic path (frontmatter, dedup bookkeeping, index structure, broken-
link detection) but cannot verify real model behavior - see the module
docstring's "Verification" note for what that would take.
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import wiki_ingest as wi


def make_analysis(entities=(), concepts=(), review_notes=""):
    return {
        "summary": "A short summary.",
        "entities": list(entities),
        "concepts": list(concepts),
        "related_existing_pages": [],
        "review_notes": review_notes,
    }


def make_generation(source_page="Source body.", entity_pages=(), concept_pages=()):
    return {
        "source_page": source_page,
        "entity_pages": list(entity_pages),
        "concept_pages": list(concept_pages),
    }


class WikiTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.wiki_dir = self.tmp / "wiki"
        self.wiki_dir.mkdir()


class TestFrontmatter(WikiTestCase):
    def test_parse_frontmatter_roundtrip(self):
        wi.write_page(self.wiki_dir, "entities", "Kreed", "Some body text.", ["doc.md"], category="npc")
        text = (self.wiki_dir / "entities" / "Kreed.md").read_text(encoding="utf-8")
        fields, body = wi.parse_frontmatter(text)
        self.assertEqual(fields["title"], "Kreed")
        self.assertEqual(fields["category"], "npc")
        self.assertEqual(fields["type"], "entity")
        self.assertIn("Some body text.", body)

    def test_parse_frontmatter_missing_returns_empty_dict(self):
        fields, body = wi.parse_frontmatter("Just plain text, no frontmatter.")
        self.assertEqual(fields, {})
        self.assertEqual(body, "Just plain text, no frontmatter.")

    def test_write_page_omits_category_line_when_not_given(self):
        wi.write_page(self.wiki_dir, "concepts", "Some Concept", "body", ["s"])
        text = (self.wiki_dir / "concepts" / "Some Concept.md").read_text(encoding="utf-8")
        self.assertNotIn("category:", text)

    def test_write_page_names_file_after_literal_title_not_a_slug(self):
        # regression: Obsidian resolves [[wikilinks]] against the filename,
        # case-insensitively - but a hyphen (from slugifying a space) is not
        # the same character as the space it replaced, so a slugified
        # filename like "boss-teedum.md" never matches [[Boss Teedum]]. The
        # file must be named after the title verbatim.
        wi.write_page(self.wiki_dir, "entities", "Boss Teedum", "body", ["s"], category="npc")
        self.assertTrue((self.wiki_dir / "entities" / "Boss Teedum.md").exists())

    def test_write_page_strips_only_filesystem_illegal_characters(self):
        filename = wi.write_page(self.wiki_dir, "entities", 'Kobold: "Bloodfang"?', "body", ["s"])
        self.assertEqual(filename, "Kobold Bloodfang")
        self.assertTrue((self.wiki_dir / "entities" / "Kobold Bloodfang.md").exists())

    def test_write_page_accumulates_sources_across_calls(self):
        # regression: sources used to be overwritten on every call instead of
        # accumulated, so merging a page into on a later ingest silently lost
        # provenance from every earlier source that contributed to it
        wi.write_page(self.wiki_dir, "entities", "Kreed", "body", ["doc1.md"], category="npc")
        wi.write_page(self.wiki_dir, "entities", "Kreed", "updated body", ["doc2.md"], category="npc")
        fields, _ = wi.parse_frontmatter((self.wiki_dir / "entities" / "Kreed.md").read_text(encoding="utf-8"))
        self.assertEqual(fields["sources"], "doc1.md, doc2.md")

    def test_write_page_repeated_source_is_not_duplicated(self):
        wi.write_page(self.wiki_dir, "entities", "Kreed", "body", ["doc1.md"], category="npc")
        wi.write_page(self.wiki_dir, "entities", "Kreed", "updated body", ["doc1.md"], category="npc")
        fields, _ = wi.parse_frontmatter((self.wiki_dir / "entities" / "Kreed.md").read_text(encoding="utf-8"))
        self.assertEqual(fields["sources"], "doc1.md")


class TestSourceLabel(unittest.TestCase):
    def test_extracts_label_from_leading_comment(self):
        text = "<!-- source: 008-057_PZO9001 Burnt Offerings.pdf -->\n\nBody text."
        self.assertEqual(wi.extract_source_label(text), "008-057_PZO9001 Burnt Offerings")

    def test_returns_none_when_no_comment(self):
        self.assertIsNone(wi.extract_source_label("Just plain text, no comment."))


class TestIndexRebuild(WikiTestCase):
    def test_groups_entities_by_category_with_uncategorized_fallback(self):
        wi.write_page(self.wiki_dir, "entities", "Kreed", "body", ["s"], category="npc")
        wi.write_page(self.wiki_dir, "entities", "Sandpoint", "body", ["s"], category="location")
        wi.write_page(self.wiki_dir, "entities", "Mystery Blob", "body", ["s"])  # no category

        wi.rebuild_index(self.wiki_dir)
        index_text = (self.wiki_dir / "index.md").read_text(encoding="utf-8")

        self.assertIn("### Npc", index_text)
        self.assertIn("### Location", index_text)
        self.assertIn("### Uncategorized", index_text)
        self.assertIn("[[Kreed]]", index_text)
        self.assertIn("[[Sandpoint]]", index_text)
        self.assertIn("[[Mystery Blob]]", index_text)

    def test_omits_sections_with_no_pages(self):
        wi.write_page(self.wiki_dir, "entities", "Kreed", "body", ["s"], category="npc")
        wi.rebuild_index(self.wiki_dir)
        index_text = (self.wiki_dir / "index.md").read_text(encoding="utf-8")
        self.assertIn("## Entities", index_text)
        self.assertNotIn("## Concepts", index_text)

    def test_sources_are_never_listed_in_index(self):
        # the index is a map of the wiki's actual content, not its ingestion
        # history - source pages still exist on disk but aren't surfaced here
        wi.write_page(self.wiki_dir, "sources", "Burnt Offerings p1-p4", "body", ["s"], category="Burnt Offerings")
        wi.rebuild_index(self.wiki_dir)
        index_text = (self.wiki_dir / "index.md").read_text(encoding="utf-8")
        self.assertNotIn("## Sources", index_text)
        self.assertNotIn("Burnt Offerings p1-p4", index_text)


class TestBrokenLinks(WikiTestCase):
    def test_flags_unresolved_wikilink(self):
        wi.write_page(self.wiki_dir, "entities", "Alice", "Friends with [[Bob]].", ["s"])
        self.assertEqual(wi.find_broken_links(self.wiki_dir), ["entities/Alice.md -> [[Bob]]"])

    def test_ignores_resolved_wikilink(self):
        wi.write_page(self.wiki_dir, "entities", "Alice", "Friends with [[Bob]].", ["s"])
        wi.write_page(self.wiki_dir, "entities", "Bob", "Friends with [[Alice]].", ["s"])
        self.assertEqual(wi.find_broken_links(self.wiki_dir), [])


class TestTitleCollisions(WikiTestCase):
    def test_detects_cross_type_duplicate(self):
        # regression: pages are keyed purely by title across all three types, so
        # the same title existing under two types silently shadows one of them
        # everywhere (index, future analyze_source context, future merges)
        wi.write_page(self.wiki_dir, "entities", "Catacombs of Wrath", "body", ["s"])
        wi.write_page(self.wiki_dir, "concepts", "Catacombs of Wrath", "body", ["s"])
        self.assertEqual(
            wi.find_title_collisions(self.wiki_dir),
            ['"Catacombs of Wrath" exists as: concepts, entities'],
        )

    def test_no_collision_when_titles_distinct(self):
        wi.write_page(self.wiki_dir, "entities", "Alice", "body", ["s"])
        wi.write_page(self.wiki_dir, "concepts", "Bob Theory", "body", ["s"])
        self.assertEqual(wi.find_title_collisions(self.wiki_dir), [])


class TestIngestFileWithMockedLLM(WikiTestCase):
    def test_creates_new_pages_and_logs_created(self):
        analysis = make_analysis(
            entities=[{"name": "Gavel Thuldrin Kreed", "description": "d", "category": "npc", "is_existing": False}],
            concepts=[{"name": "Blackscour Taint", "description": "d", "is_existing": False}],
        )
        generation = make_generation(
            entity_pages=[{"title": "Gavel Thuldrin Kreed", "content": "Entity body."}],
            concept_pages=[{"title": "Blackscour Taint", "content": "Concept body."}],
        )
        src = self.tmp / "doc.md"
        src.write_text("some source text", encoding="utf-8")

        with patch.object(wi, "analyze_source", return_value=analysis), patch.object(wi, "generate_pages", return_value=generation):
            log_entries = wi.ingest_file(None, "model", src, self.wiki_dir)

        self.assertTrue(any("created entities/Gavel Thuldrin Kreed.md" in e for e in log_entries))
        self.assertTrue(any("created concepts/Blackscour Taint.md" in e for e in log_entries))
        entity_text = (self.wiki_dir / "entities" / "Gavel Thuldrin Kreed.md").read_text(encoding="utf-8")
        self.assertIn("category: npc", entity_text)

    def test_second_ingest_with_is_existing_reuses_same_page_not_a_duplicate(self):
        first_analysis = make_analysis(
            entities=[{"name": "Gavel Thuldrin Kreed", "description": "d", "category": "npc", "is_existing": False}]
        )
        first_generation = make_generation(entity_pages=[{"title": "Gavel Thuldrin Kreed", "content": "First body."}])
        doc1 = self.tmp / "doc1.md"
        doc1.write_text("first source", encoding="utf-8")
        with patch.object(wi, "analyze_source", return_value=first_analysis), patch.object(wi, "generate_pages", return_value=first_generation):
            wi.ingest_file(None, "model", doc1, self.wiki_dir)

        # a later source names the same NPC and correctly resolves it as existing
        second_analysis = make_analysis(
            entities=[{"name": "Gavel Thuldrin Kreed", "description": "d", "category": "npc", "is_existing": True}]
        )
        second_generation = make_generation(
            entity_pages=[{"title": "Gavel Thuldrin Kreed", "content": "Updated body with more info."}]
        )
        doc2 = self.tmp / "doc2.md"
        doc2.write_text("second source", encoding="utf-8")
        with patch.object(wi, "analyze_source", return_value=second_analysis), patch.object(wi, "generate_pages", return_value=second_generation):
            log_entries = wi.ingest_file(None, "model", doc2, self.wiki_dir)

        self.assertTrue(any("merged into entities/Gavel Thuldrin Kreed.md" in e for e in log_entries))
        entity_files = list((self.wiki_dir / "entities").glob("*.md"))
        self.assertEqual(len(entity_files), 1)  # still just one page, not duplicated
        entity_text = entity_files[0].read_text(encoding="utf-8")
        self.assertIn("Updated body with more info.", entity_text)
        # regression: sources used to be overwritten, not accumulated, on merge
        fields, _ = wi.parse_frontmatter(entity_text)
        self.assertIn(str(doc1), fields["sources"])
        self.assertIn(str(doc2), fields["sources"])

    def test_source_text_is_truncated_to_max_chars(self):
        captured = {}

        def fake_analyze(client, model, path, text, index_summary):
            captured["text"] = text
            return make_analysis()

        src = self.tmp / "big.md"
        src.write_text("x" * 1000, encoding="utf-8")

        with patch.object(wi, "analyze_source", fake_analyze), \
             patch.object(wi, "generate_pages", return_value=make_generation()), \
             patch.object(wi, "MAX_CHARS", 10):
            wi.ingest_file(None, "model", src, self.wiki_dir)

        self.assertEqual(len(captured["text"]), 10)

    def test_generate_pages_receives_source_text(self):
        # regression: generate_pages used to only see bare entity/concept names,
        # never the source text itself - with nothing to ground against, page
        # depth couldn't scale to what the source actually supported
        captured = {}

        def fake_generate(client, model, path, text, analysis, existing_context):
            captured["text"] = text
            return make_generation()

        src = self.tmp / "doc.md"
        src.write_text("distinctive source text", encoding="utf-8")

        with patch.object(wi, "analyze_source", return_value=make_analysis()), \
             patch.object(wi, "generate_pages", fake_generate):
            wi.ingest_file(None, "model", src, self.wiki_dir)

        self.assertEqual(captured["text"], "distinctive source text")

    def test_review_notes_are_logged(self):
        analysis = make_analysis(review_notes="Contradicts an earlier source about Kreed's allegiance.")
        with patch.object(wi, "analyze_source", return_value=analysis), patch.object(wi, "generate_pages", return_value=make_generation()):
            src = self.tmp / "doc.md"
            src.write_text("source text", encoding="utf-8")
            log_entries = wi.ingest_file(None, "model", src, self.wiki_dir)
        self.assertTrue(any(e.startswith("REVIEW:") for e in log_entries))

    def test_missing_entity_pages_key_does_not_crash(self):
        # regression: a real run found the model sometimes omits entity_pages
        # entirely (rather than returning []) when it has nothing to report -
        # this used to raise a bare KeyError and abort the whole file
        analysis = make_analysis(entities=[{"name": "Someone", "description": "d", "category": "npc", "is_existing": False}])
        generation = {"source_page": "Source body.", "concept_pages": []}  # entity_pages omitted entirely
        src = self.tmp / "doc.md"
        src.write_text("source text", encoding="utf-8")

        with patch.object(wi, "analyze_source", return_value=analysis), patch.object(wi, "generate_pages", return_value=generation):
            log_entries = wi.ingest_file(None, "model", src, self.wiki_dir)

        self.assertTrue(any("omitted entity_pages" in e for e in log_entries))
        self.assertFalse((self.wiki_dir / "entities").exists())  # nothing was written - never even created the dir

    def test_missing_concept_pages_key_still_writes_entities_already_processed(self):
        # regression: entities are written before concept_pages is read, so a
        # missing concept_pages key used to lose already-written entities too
        # (the exception aborted ingest_file before it could return its log) -
        # confirm entities now survive and get logged even when concepts don't
        analysis = make_analysis(entities=[{"name": "Someone", "description": "d", "category": "npc", "is_existing": False}])
        generation = {"source_page": "Source body.", "entity_pages": [{"title": "Someone", "content": "body"}]}
        src = self.tmp / "doc.md"
        src.write_text("source text", encoding="utf-8")

        with patch.object(wi, "analyze_source", return_value=analysis), patch.object(wi, "generate_pages", return_value=generation):
            log_entries = wi.ingest_file(None, "model", src, self.wiki_dir)

        self.assertTrue(any("created entities/Someone.md" in e for e in log_entries))
        self.assertTrue(any("omitted concept_pages" in e for e in log_entries))
        self.assertTrue((self.wiki_dir / "entities" / "Someone.md").exists())

    def test_malformed_entity_entry_is_skipped_not_fatal(self):
        analysis = make_analysis()
        generation = make_generation(entity_pages=[{"title": "Missing Content"}])  # no "content" key
        src = self.tmp / "doc.md"
        src.write_text("source text", encoding="utf-8")

        with patch.object(wi, "analyze_source", return_value=analysis), patch.object(wi, "generate_pages", return_value=generation):
            log_entries = wi.ingest_file(None, "model", src, self.wiki_dir)

        self.assertTrue(any("skipped a malformed entity_pages entry" in e for e in log_entries))


if __name__ == "__main__":
    unittest.main(verbosity=2)
