import pyarrow as pa
import pyarrow.parquet as pq

from projects.encoder.tokeniser import SPECIAL_TOKENS, article_texts, learn_vocabulary, sample_texts

TEXTS = ["the cat sat on the mat .", "the cat ate the hat .", "a cat and a hat and a mat ."] * 20


def test_special_tokens_take_the_lowest_ids_in_order():
    tokeniser = learn_vocabulary(TEXTS, 300)
    assert [tokeniser.token_to_id(token) for token in SPECIAL_TOKENS] == [0, 1, 2, 3]


def test_vocabulary_holds_every_byte_so_unseen_text_still_encodes_and_decodes_back():
    tokeniser = learn_vocabulary(TEXTS, 300)
    assert 4 + 256 < tokeniser.get_vocab_size() <= 300
    text = "Zürich costs £5, naïve café 東京!"
    assert tokeniser.decode(tokeniser.encode(text).ids) == text


def test_a_frequent_word_becomes_one_piece_and_its_form_after_a_space_is_a_different_piece():
    tokeniser = learn_vocabulary(TEXTS, 300)
    assert tokeniser.encode("the cat", add_special_tokens=False).tokens == ["the", "Ġcat"]
    assert tokeniser.token_to_id("cat") != tokeniser.token_to_id("Ġcat")


def test_a_smaller_vocabulary_splits_the_same_text_into_more_pieces():
    small, large = learn_vocabulary(TEXTS, 264), learn_vocabulary(TEXTS, 300)
    assert len(small.encode(TEXTS[0]).ids) > len(large.encode(TEXTS[0]).ids)


def test_article_texts_yields_the_text_column_in_order(tmp_path):
    pq.write_table(pa.Table.from_pylist([{"id": "1", "text": "one"}, {"id": "2", "text": "two"}]), tmp_path / "in.parquet")
    assert list(article_texts(tmp_path / "in.parquet")) == ["one", "two"]


def test_sample_texts_counts_across_files_so_spacing_stays_even_where_files_join(tmp_path):
    paths = []
    for number, texts in enumerate([["a0", "a1", "a2"], ["b3"], ["c4", "c5", "c6"]]):
        paths.append(tmp_path / f"{number}.parquet")
        pq.write_table(pa.Table.from_pylist([{"text": text} for text in texts]), paths[-1])
    assert list(sample_texts(paths, 2)) == ["a0", "a2", "c4", "c6"]
    assert list(sample_texts(paths, 1)) == ["a0", "a1", "a2", "b3", "c4", "c5", "c6"]


def test_a_single_text_is_wrapped_in_cls_and_sep():
    tokeniser = learn_vocabulary(TEXTS, 300)
    assert tokeniser.encode("the cat").tokens == ["[CLS]", "the", "Ġcat", "[SEP]"]


def test_a_pair_has_two_separators_with_the_second_text_between_them():
    tokeniser = learn_vocabulary(TEXTS, 300)
    assert tokeniser.encode("the cat", "the hat").tokens == ["[CLS]", "the", "Ġcat", "[SEP]", "the", "Ġhat", "[SEP]"]


def test_an_accent_typed_as_two_code_points_gives_the_same_ids_as_one():
    tokeniser = learn_vocabulary(TEXTS, 300)
    assert "caf\u00e9" != "cafe\u0301"
    assert tokeniser.encode("caf\u00e9").ids == tokeniser.encode("cafe\u0301").ids


def test_sample_texts_can_skip_whole_row_groups_so_most_of_a_file_is_never_read(tmp_path):
    first, second = tmp_path / "0.parquet", tmp_path / "1.parquet"
    pq.write_table(pa.Table.from_pylist([{"text": text} for text in ["a0", "a1", "a2", "a3", "a4", "a5"]]), first, row_group_size=2)
    pq.write_table(pa.Table.from_pylist([{"text": text} for text in ["b0", "b1", "b2", "b3"]]), second, row_group_size=2)
    assert list(sample_texts([first, second], 1, every_group=2)) == ["a0", "a1", "a4", "a5", "b2", "b3"]
    assert list(sample_texts([first, second], 2, every_group=2)) == ["a0", "a4", "b2"]
