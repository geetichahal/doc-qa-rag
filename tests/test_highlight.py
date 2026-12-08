"""Tests for locating and highlighting cited passages on PDF pages."""

from pathlib import Path

import pytest

from src.highlight import find_passage, page_count, render_page

PAGE = "We trained on the standard WMT 2014\nEnglish-German dataset consisting of about 4.5 million\nsentence pairs."


def test_exact_match_ignoring_line_breaks_and_spacing():
    start, end = find_passage(PAGE, "standard WMT 2014 English-German   dataset")
    assert PAGE[start:end] == "standard WMT 2014\nEnglish-German dataset"


def test_case_insensitive():
    assert find_passage(PAGE, "WE TRAINED ON THE STANDARD") is not None


def test_falls_back_to_matching_start_and_end():
    # The middle differs (e.g. a ligature or hyphenation), but start and end are found.
    passage = ("We trained on the standard WMT 2014 English-German d@t@set consisting of about "
               "4.5 million sentence pairs.")
    start, end = find_passage(PAGE, passage)
    assert PAGE[start:end].startswith("We trained") and PAGE[start:end].endswith("pairs.")


def test_not_found():
    assert find_passage(PAGE, "This sentence is not on the page at all, anywhere, in any form whatsoever.") is None
    assert find_passage("", "x") is None and find_passage(PAGE, "   ") is None


SAMPLE = Path(__file__).resolve().parent.parent / "data" / "attention.pdf"


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample PDF not downloaded (data/ is git-ignored)")
def test_render_with_and_without_highlight():
    data = SAMPLE.read_bytes()
    assert page_count(data) == 15
    plain, hl_plain = render_page(data, 7)
    marked, hl = render_page(data, 7, "We used the Adam optimizer")
    assert plain.startswith(b"\x89PNG") and not hl_plain and hl and plain != marked
    _, missing = render_page(data, 7, "text that is definitely not on page seven of this paper at all")
    assert not missing
