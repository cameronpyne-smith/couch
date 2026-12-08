from projects.ordo_enrich.compose import DUE, NOTHING, RECUR, START

TAGS = [NOTHING, DUE, START, RECUR]
CLASSES = {
    "difficulty": ["low", "medium", "high"],
    "priority": ["low", "normal", "high"],
    "minutes": [0, 10, 30, 60, 120, 240],
    "recur_kind": ["", "every", "after"],
}
MINUTE_LIMITS = [0, 15, 45, 90, 180]


def token_tags(words, tags, tokeniser):
    ids, tag_ids = [], []
    for word, tag in zip(words, tags):
        word_ids = tokeniser.encode_word(word)
        ids.extend(word_ids)
        tag_ids.extend([TAGS.index(tag)] * len(word_ids))
    return ids, tag_ids


def minutes_bucket(minutes):
    return sum(minutes > limit for limit in MINUTE_LIMITS)


def class_ids(row):
    known = {name: row[name] for name in CLASSES if row.get(name) is not None}
    return {name: minutes_bucket(value) if name == "minutes" else CLASSES[name].index(value) for name, value in known.items()}


def encode_example(row, tokeniser):
    ids, tag_ids = token_tags(row["words"], row["tags"], tokeniser)
    return {"ids": ids, "tags": tag_ids, "classes": class_ids(row)}
