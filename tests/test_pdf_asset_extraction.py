#!/usr/bin/env python3
"""
Tests for pdf_asset_extraction.py. Run with:  python tests/test_pdf_asset_extraction.py

Builds a small synthetic PDF (via pymupdf directly, no external fixture files)
so tests don't depend on anything in the gitignored source/ directory.
"""
import io
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pdf_asset_extraction as ptm

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_image(path, base_color, size=(256, 256)):  # must clear MIN_IMAGE_DIMENSION (200px)
    """A gradient, not a flat color - flat colors all hash identically (every
    pixel equals the mean), which would make unrelated images alias together.
    High-variance by construction - stands in for detailed "real art"."""
    img = Image.new("RGB", size)
    pixels = img.load()
    for x in range(size[0]):
        factor = x / size[0]
        pixels_row_color = tuple(int(c * factor + 30) for c in base_color)
        for y in range(size[1]):
            pixels[x, y] = pixels_row_color
    img.save(path)


def make_texture(path, base_color, size, noise=10, seed=42):
    """Mostly-flat color with small per-pixel jitter - low-variance by
    construction, standing in for a scanned paper/parchment background."""
    rng = random.Random(seed)
    img = Image.new("RGB", size)
    pixels = img.load()
    for x in range(size[0]):
        for y in range(size[1]):
            jitter = rng.randint(-noise, noise)
            pixels[x, y] = tuple(max(0, min(255, c + jitter)) for c in base_color)
    img.save(path)


def make_synthetic_pdf(pdf_path, border_png, art_pngs):
    """4 pages: a border image repeated on every page (decorative - should be
    dropped) plus one unique "art" image on each of the first two pages
    (should survive dedup)."""
    doc = fitz.open()
    for i in range(4):
        page = doc.new_page(width=300, height=400)
        page.insert_text((20, 20), f"Page {i + 1} heading.\nBody text for page {i + 1}.")
        page.insert_image(fitz.Rect(20, 40, 120, 60), filename=str(border_png))
        if i < len(art_pngs):
            page.insert_image(fitz.Rect(20, 100, 220, 300), filename=str(art_pngs[i]))
    doc.save(str(pdf_path))
    doc.close()


class TestPureFunctions(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(ptm.slugify("Sandpoint, LIGHT of the Lost Coast"), "sandpoint-light-of-the-lost-coast")
        self.assertEqual(ptm.slugify("   "), "untitled")
        self.assertEqual(ptm.slugify("a__b--c"), "a-b-c")

    def test_clean_markdown_strips_html_and_collapses_blank_lines(self):
        raw = "**d%**<br>01-52|**Rumor**<br>text<u>underlined</u>\n\n\n\n\nnext para"
        cleaned = ptm.clean_markdown(raw)
        self.assertNotIn("<br", cleaned)
        self.assertNotIn("<u>", cleaned)
        self.assertNotIn("</u>", cleaned)
        self.assertNotIn("underlined</u>", cleaned)
        self.assertIn("underlined", cleaned)  # tag stripped, text kept
        self.assertNotIn("\n\n\n", cleaned)

    def test_hamming_distance(self):
        self.assertEqual(ptm.hamming_distance(0b1010, 0b1010), 0)
        self.assertEqual(ptm.hamming_distance(0b1111, 0b0000), 4)
        self.assertEqual(ptm.hamming_distance(0b1000, 0b0000), 1)

    def test_fix_broken_paragraphs_rejoins_mid_sentence_breaks(self):
        # real example from Advanced Class Origins.pdf, pages 5-8: pymupdf4llm
        # misread mid-sentence line wraps as paragraph breaks, twice in a row
        raw = (
            "**Geb** : Arcanists who are interested in \n\n"
            "the necromantic arts often travel to the undead nation of Geb "
            "to join the ranks of researchers known as twilight sages. Captivated by \n\n"
            "the study of death, these obsessive arcanists make use of the academic "
            "resources available at the colleges of Yled."
        )
        fixed = ptm.fix_broken_paragraphs(raw)
        self.assertEqual(fixed.count("\n\n"), 0)
        self.assertIn("interested in the necromantic arts", fixed)
        self.assertIn("Captivated by the study of death", fixed)

    def test_fix_broken_paragraphs_keeps_real_paragraph_breaks(self):
        raw = "This sentence is complete.\n\nA new paragraph starts here."
        self.assertEqual(ptm.fix_broken_paragraphs(raw), raw)

    def test_fix_broken_paragraphs_does_not_merge_across_structure(self):
        raw = "Some intro text without a period\n\n# A Heading\n\n- a list item"
        fixed = ptm.fix_broken_paragraphs(raw)
        self.assertIn("Some intro text without a period\n\n# A Heading", fixed)
        self.assertIn("# A Heading\n\n- a list item", fixed)

    def test_strip_page_number_artifacts_removes_isolated_bold_numbers(self):
        raw = "Some real content here.\n\n**25**\n\nMore real content."
        stripped = ptm.strip_page_number_artifacts(raw)
        self.assertNotIn("**25**", stripped)
        self.assertIn("Some real content here.", stripped)
        self.assertIn("More real content.", stripped)

    def test_strip_page_number_artifacts_keeps_numbers_within_real_content(self):
        raw = "The party earns **25** gold pieces for the quest."
        self.assertEqual(ptm.strip_page_number_artifacts(raw), raw)

    def test_clean_markdown_collapses_seam_left_by_removed_page_number(self):
        # regression: a trailing "**25**" footer plus surrounding blank lines
        # used to survive as 3+ line breaks once removed
        raw = "Page content ends here.\n\n**25**\n\n\n"
        cleaned = ptm.clean_markdown(raw)
        self.assertNotIn("\n\n\n", cleaned)
        self.assertNotIn("**25**", cleaned)


class TestTransparency(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_transparent_cutout_composites_onto_white_not_black(self):
        # PDF "cutout" art is usually a base image + a separate soft mask for
        # transparency - the base layer's "hidden" pixels are often filled
        # with black, which is what used to show through once the mask was
        # dropped by extract_image() instead of applied.
        rgba = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
        pixels = rgba.load()
        for x in range(300):
            for y in range(300):
                pixels[x, y] = (200, 30, 30, 255) if (100 <= x < 200 and 100 <= y < 200) else (0, 0, 0, 0)
        png_path = self.tmp / "cutout.png"
        rgba.save(png_path)

        pdf_path = self.tmp / "cutout.pdf"
        doc = fitz.open()
        page = doc.new_page(width=300, height=300)
        page.insert_image(fitz.Rect(0, 0, 300, 300), filename=str(png_path))
        doc.save(str(pdf_path))
        doc.close()

        doc = fitz.open(str(pdf_path))
        xref = doc[0].get_images()[0][0]
        info = doc.extract_image(xref)
        self.assertIsNotNone(info.get("smask"))  # sanity check the test setup itself

        image_bytes, ext = ptm.composite_onto_white(doc, xref, info)
        result = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        self.assertEqual(ext, "png")
        self.assertEqual(result.getpixel((10, 10)), (255, 255, 255))  # was transparent+black -> now white
        self.assertEqual(result.getpixel((150, 150)), (200, 30, 30))  # the actual art is untouched

    def test_image_without_mask_is_returned_unchanged(self):
        opaque = self.tmp / "opaque.png"
        Image.new("RGB", (250, 250), (10, 20, 30)).save(opaque)
        pdf_path = self.tmp / "opaque.pdf"
        doc = fitz.open()
        page = doc.new_page(width=250, height=250)
        page.insert_image(fitz.Rect(0, 0, 250, 250), filename=str(opaque))
        doc.save(str(pdf_path))
        doc.close()

        doc = fitz.open(str(pdf_path))
        xref = doc[0].get_images()[0][0]
        info = doc.extract_image(xref)
        image_bytes, ext = ptm.composite_onto_white(doc, xref, info)
        self.assertEqual(image_bytes, info["image"])
        self.assertEqual(ext, info["ext"])


class TestImageDedup(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_frequent_near_duplicates_dropped_down_to_the_largest_unique_ones_kept(self):
        border_paths = []
        for i in range(4):
            p = self.tmp / f"border{i}.png"
            size = (300, 300) if i == 0 else (256, 256)  # one is bigger - should be the survivor
            make_image(p, base_color=(200, 200, 200), size=size)
            border_paths.append(p)
        biggest_border = border_paths[0]

        art1 = self.tmp / "art1.png"
        art2 = self.tmp / "art2.png"
        make_image(art1, base_color=(255, 0, 0))
        make_image(art2, base_color=(0, 0, 255))

        to_drop = ptm.find_duplicates_to_drop(border_paths + [art1, art2])

        self.assertEqual(to_drop, set(border_paths) - {biggest_border})
        self.assertNotIn(art1, to_drop)
        self.assertNotIn(art2, to_drop)

    def test_two_near_identical_images_dedupe_to_the_larger_one(self):
        # regression: 2 copies used to survive untouched (bug) - should dedupe to 1
        small, big = self.tmp / "a.png", self.tmp / "b.png"
        make_image(small, base_color=(10, 20, 30), size=(200, 200))
        make_image(big, base_color=(10, 20, 30), size=(400, 400))
        to_drop = ptm.find_duplicates_to_drop([small, big])
        self.assertEqual(to_drop, {small})

    def test_cropped_texture_variants_dedupe_via_color_signature(self):
        # same low-variance "paper" color/noise, but different crop shape/size
        # and a different random seed (so the spatial average-hash - which
        # would otherwise trivially match near-flat images - is not what's
        # being exercised here); looks_like_same_texture is what should catch it
        texture_a = self.tmp / "texture_a.png"
        texture_b = self.tmp / "texture_b.png"
        make_texture(texture_a, base_color=(180, 130, 70), size=(260, 400), seed=1)  # 104,000 px^2
        make_texture(texture_b, base_color=(183, 133, 73), size=(700, 400), seed=2)  # 280,000 px^2, kept
        illustration = self.tmp / "illustration.png"
        make_image(illustration, base_color=(20, 20, 200), size=(600, 800))

        to_drop = ptm.find_duplicates_to_drop([texture_a, texture_b, illustration])

        self.assertEqual(to_drop, {texture_a})  # texture_b is larger, kept
        self.assertNotIn(illustration, to_drop)

    def test_looks_like_same_texture_rejects_detailed_art(self):
        art_sig = ((90, 90, 100), 48)  # (means, std) - std too high, looks like real art
        texture_sig = ((92, 91, 101), 15)  # colors close, but one side isn't texture-like
        self.assertFalse(ptm.looks_like_same_texture(art_sig, texture_sig))

    def test_looks_like_same_texture_rejects_different_colored_textures(self):
        texture_a = ((180, 130, 70), 15)
        texture_b = ((110, 80, 40), 15)  # low variance on both sides, but different color family
        self.assertFalse(ptm.looks_like_same_texture(texture_a, texture_b))

    def test_looks_like_background_flags_flat_textures_not_detailed_art(self):
        texture = self.tmp / "texture.png"
        art = self.tmp / "art.png"
        make_texture(texture, base_color=(180, 130, 70), size=(256, 256))
        make_image(art, base_color=(220, 180, 40))
        self.assertTrue(ptm.looks_like_background(texture))
        self.assertFalse(ptm.looks_like_background(art))


class TestChooseMode(unittest.TestCase):
    def test_explicit_mode_skips_prompt(self):
        with patch("builtins.input") as mock_input:
            self.assertEqual(ptm.choose_mode("both"), "both")
            mock_input.assert_not_called()

    def test_prompt_choice_2_means_both(self):
        with patch("builtins.input", return_value="2"):
            self.assertEqual(ptm.choose_mode(None), "both")

    def test_prompt_choice_1_or_anything_else_means_md_only(self):
        with patch("builtins.input", return_value="1"):
            self.assertEqual(ptm.choose_mode(None), "md")
        with patch("builtins.input", return_value=""):
            self.assertEqual(ptm.choose_mode(None), "md")


class TestColumnDetection(unittest.TestCase):
    def make_page(self, width=600, height=800):
        doc = fitz.open()
        self.addCleanup(doc.close)
        return doc.new_page(width=width, height=height)

    def test_single_column_page_is_not_flagged(self):
        page = self.make_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 700), "Body text. " * 200, fontsize=10)
        self.assertIsNone(ptm.detect_columns(page))

    def test_genuine_side_by_side_columns_are_detected(self):
        page = self.make_page()
        page.insert_textbox(fitz.Rect(50, 50, 280, 700), "Left column text. " * 100, fontsize=10)
        page.insert_textbox(fitz.Rect(320, 50, 550, 700), "Right column text. " * 100, fontsize=10)
        columns = ptm.detect_columns(page)
        self.assertEqual(len(columns), 2)

    def test_narrow_centered_block_with_unrelated_footer_is_not_columns(self):
        # regression: a narrow, merely-centered block (e.g. a credits list)
        # plus an unrelated small footer note in a page corner used to be
        # misread as two side-by-side columns, since both are "narrow" by
        # width alone - they don't co-occur vertically, so aren't real columns
        page = self.make_page()
        page.insert_textbox(fitz.Rect(150, 50, 450, 400), "Credits list text. " * 40, fontsize=10)
        page.insert_textbox(fitz.Rect(400, 700, 550, 750), "Publisher address footer.", fontsize=8)
        self.assertIsNone(ptm.detect_columns(page))


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        border = self.tmp / "border.png"
        art1 = self.tmp / "art1.png"
        art2 = self.tmp / "art2.png"
        make_image(border, base_color=(180, 180, 180))
        make_image(art1, base_color=(255, 0, 0))
        make_image(art2, base_color=(0, 0, 255))

        self.source_dir = self.tmp / "source"
        self.source_dir.mkdir()
        self.pdf_path = self.source_dir / "sample doc.pdf"  # space in name - regression check
        make_synthetic_pdf(self.pdf_path, border, [art1, art2])

        self.out_dir = self.tmp / "assets"
        self.md_dir = self.out_dir / "md"
        self.images_dir = self.out_dir / "images"
        self.staging_root = self.out_dir / ".staging"
        self.md_dir.mkdir(parents=True)
        self.images_dir.mkdir(parents=True)
        self.staging_root.mkdir(parents=True)

    def test_small_images_are_never_kept_even_if_unique(self):
        small = self.tmp / "thumbnail.png"
        make_image(small, base_color=(255, 128, 0), size=(120, 120))  # below MIN_IMAGE_DIMENSION
        pdf_path = self.source_dir / "thumbnail only.pdf"
        doc = fitz.open()
        page = doc.new_page(width=300, height=400)
        page.insert_image(fitz.Rect(20, 20, 140, 140), filename=str(small))
        doc.save(str(pdf_path))
        doc.close()

        ptm.process_pdf(pdf_path, self.md_dir, self.images_dir, self.staging_root, pages_per_chunk=4, mode="both")

        self.assertEqual(list(self.images_dir.glob("*")), [])

    def test_standalone_background_is_dropped_even_without_a_duplicate(self):
        texture = self.tmp / "scroll.png"
        make_texture(texture, base_color=(180, 130, 70), size=(300, 400))  # unique - only appears once
        pdf_path = self.source_dir / "scroll only.pdf"
        doc = fitz.open()
        page = doc.new_page(width=500, height=600)
        page.insert_image(fitz.Rect(20, 20, 320, 420), filename=str(texture))
        doc.save(str(pdf_path))
        doc.close()

        ptm.process_pdf(pdf_path, self.md_dir, self.images_dir, self.staging_root, pages_per_chunk=4, mode="both")

        self.assertEqual(list(self.images_dir.glob("*")), [])

    def test_md_only_mode_has_no_images_and_no_placeholders(self):
        ptm.process_pdf(self.pdf_path, self.md_dir, self.images_dir, self.staging_root, pages_per_chunk=4, mode="md")

        self.assertEqual(list(self.images_dir.glob("*")), [])
        chunks = list(self.md_dir.glob("*.md"))
        self.assertEqual(len(chunks), 1)
        text = chunks[0].read_text(encoding="utf-8")
        self.assertNotIn("![](", text)
        self.assertIn("Page 1 heading", text)

    def test_both_mode_dedupes_images_and_adds_placeholders_only_for_kept_ones(self):
        ptm.process_pdf(self.pdf_path, self.md_dir, self.images_dir, self.staging_root, pages_per_chunk=4, mode="both")

        kept = sorted(p.name for p in self.images_dir.glob("*"))
        self.assertEqual(len(kept), 2)  # border dropped (4 pages > MAX_DECORATIVE_REUSE), art1/art2 kept

        chunk_text = next(self.md_dir.glob("*.md")).read_text(encoding="utf-8")
        for name in kept:
            self.assertIn(f"![](../images/{name})", chunk_text)
        self.assertEqual(chunk_text.count("![]("), 2)  # no leftover ref to the dropped border

    def test_rerun_is_idempotent(self):
        ptm.process_pdf(self.pdf_path, self.md_dir, self.images_dir, self.staging_root, pages_per_chunk=4, mode="both")
        first_images = sorted(p.name for p in self.images_dir.glob("*"))

        ptm.process_pdf(self.pdf_path, self.md_dir, self.images_dir, self.staging_root, pages_per_chunk=4, mode="both")
        second_images = sorted(p.name for p in self.images_dir.glob("*"))

        self.assertEqual(first_images, second_images)
        self.assertFalse(list(self.staging_root.glob("*")))  # staging always cleaned up

    def test_cli_with_explicit_mode_does_not_block_on_input(self):
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "pdf_asset_extraction.py"), str(self.source_dir),
             "--out-dir", str(self.out_dir), "--mode", "md"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(list(self.md_dir.glob("*.md")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
