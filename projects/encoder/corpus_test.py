import pyarrow as pa
import pyarrow.parquet as pq

from projects.encoder.corpus import clean, clean_file, held_back_positions


def test_clean_cuts_from_the_first_references_or_external_links_heading():
    text = "A band from Leeds.\n\nHistory\nFormed in 1990.\n\nReferences\n\nExternal links\n Official site\n\nBands from Leeds"
    assert clean(text) == "A band from Leeds.\n\nHistory\nFormed in 1990."
    assert clean("Intro.\n\nExternal links \n A site") == "Intro."


def test_clean_keeps_the_word_references_inside_a_sentence_and_other_headings():
    text = "The book has many references.\n\nSee also\nOther book\n\nNotes\nA note."
    assert clean(text) == text


def test_clean_tidies_spaces_line_breaks_and_unicode_form():
    assert clean("one \t\ntwo\n\n\n\nthree four.  ") == "one\ntwo\n\nthree four."
    assert clean("café") == "café"


def test_clean_of_an_article_that_is_only_a_tail_is_empty():
    assert clean("References\n A source") == ""


def test_held_back_positions_choose_the_asked_number_once_each_and_repeat_for_a_seed():
    first = held_back_positions([5, 0, 7], 6, 0)
    assert [len(positions) for positions in first] != [0, 0, 0]
    assert sum(len(positions) for positions in first) == 6
    assert all(position < count for positions, count in zip(first, [5, 0, 7]) for position in positions)
    assert held_back_positions([5, 0, 7], 6, 0) == first
    assert held_back_positions([5, 0, 7], 6, 1) != first


def test_clean_file_writes_kept_rows_returns_held_back_rows_and_drops_empty_ones(tmp_path):
    rows = [
        {"id": "1", "url": "u", "title": "A", "text": "Alpha.\n\nReferences\nx"},
        {"id": "2", "url": "u", "title": "B", "text": "Beta. "},
        {"id": "3", "url": "u", "title": "C", "text": "References"},
    ]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "in.parquet")
    back, stats = clean_file((tmp_path / "in.parquet", tmp_path / "out.parquet", {1}))
    assert pq.read_table(tmp_path / "out.parquet").to_pylist() == [{"id": "1", "title": "A", "text": "Alpha."}]
    assert back == [{"id": "2", "title": "B", "text": "Beta."}]
    assert stats["articles"] == 3 and stats["dropped as empty"] == 1 and stats["tail cut"] == 2


def test_clean_drops_short_heading_lines_left_at_the_end_with_nothing_under_them():
    assert clean("Opening sentence.\n\nCareer\n\nShe played.\n\nCharts\n\nNotes") == "Opening sentence.\n\nCareer\n\nShe played."


def test_clean_keeps_a_last_line_that_is_a_sentence_a_list_or_the_only_paragraph():
    assert clean("Intro.\n\nIt ended in 1990.") == "Intro.\n\nIt ended in 1990."
    assert clean("Intro.\n\nSee also\n First item\n Second item") == "Intro.\n\nSee also\n First item\n Second item"
    assert clean("Notes") == "Notes"
