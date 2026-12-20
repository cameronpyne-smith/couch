from projects.encoder.benchmark import get_train_and_validation


def test_sst2_validation_has_872_rows_labelled_0_or_1():
    _, validation = get_train_and_validation("sst2")
    assert len(validation) == 872
    assert set(validation["label"]) == {0, 1}


def test_sst2_train_has_67349_rows_with_a_sentence_and_a_label():
    train, _ = get_train_and_validation("sst2")
    assert len(train) == 67349
    assert {"sentence", "label"} <= set(train.column_names)
