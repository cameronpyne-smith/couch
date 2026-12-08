import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

DUE, START, RECUR, NOTHING = "due", "start", "recur", "O"
FIELDS = {"due_phrase": DUE, "start_phrase": START, "recur_phrase": RECUR}

WEEKDAYS = {"monday": ["mon"], "tuesday": ["tue", "tues"], "wednesday": ["wed", "weds"], "thursday": ["thu", "thurs"], "friday": ["fri"], "saturday": ["sat"], "sunday": ["sun"]}
MONTHS = {"january": "jan", "february": "feb", "march": "mar", "april": "apr", "may": "may", "june": "jun", "july": "jul", "august": "aug", "september": "sept", "october": "oct", "november": "nov", "december": "dec"}
NUMBERS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten", 12: "twelve"}
UNITS = ["day", "week", "month", "year"]
TIMES = ["9am", "8am", "10am", "noon", "1pm", "5pm", "6pm", "9:30", "14:00", "17:30", "8pm"]
SEASONS = ["spring", "summer", "autumn", "winter"]
OCCASIONS = ["Christmas", "Easter", "Christmas Eve", "New Year", "the new year", "Q1", "Q2", "Q3", "Q4"]
EVENTS = ["meeting", "release", "deploy", "audit", "wedding", "trip", "party", "sprint", "review", "demo", "launch", "inspection", "appointment", "interview", "exam", "conference", "meetup", "renewal", "holiday", "deadline", "visit", "service", "departure", "handover"]
CLAUSES = ["I go on leave", "we fly", "it expires", "they arrive", "it goes back", "term starts", "the offer ends", "we move", "the guests arrive", "it runs out", "the sale ends", "we exchange"]
LAST_THINGS = ["one", "time", "order", "service", "clean", "review", "renewal", "visit", "run", "test", "check", "switch", "report", "fix", "rebuild", "session", "payment", "change", "top-up", "backup"]
LARGE_COUNTS = [7, 14, 18, 24, 30, 36, 48, 60, 90]
PARTS = ["morning", "afternoon", "evening", "night"]
NAMES = ["John", "Priya", "Sam", "Helen", "Dave", "Aisha", "Tom", "Kate", "Marek", "Fred"]

TAILS = [
    "and let {name} know",
    "then file the receipt",
    "and keep the confirmation email",
    "and send {name} a photo",
    "and add it to the shared notes",
    "then tidy up afterwards",
    "and check the price first",
    "and ask about the warranty",
    "and tell {name} how it went",
    "then update the spreadsheet",
    "and write down what worked",
    "and copy {name} in",
]
TRAP_TAILS = [
    "and let {name} know when it's done",
    "after lunch with {name}",
    "once the nightly backup has finished",
    "for the {Weekday} club",
    "and update the monthly budget sheet",
    "using the {Month} figures",
    "and add it to the 2027 calendar",
    "and reply to yesterday's message from {name}",
    "then fix the weekly report template",
    "when there's a spare minute",
    "and check the daily spend tracker",
    "for {name}'s {Month} trip",
    "and compare it with the {Month} statement",
    "before the {Weekday} quiz team notices",
    "about the {Weekday} {event}",
    "for the {Month} {event}",
    "from the {Weekday} {event} notes",
    "in the night mode settings",
    "with the weekend rates",
    "for date night",
    "on the daily planner page",
    "using last year's notes",
    "from {name}'s morning email",
    "for the {Season} catalogue",
    "in the Christmas folder",
    "at the weekend market stall",
    "before the {event}",
    "after the {event}",
    "by the next {event}",
    "once the {event} is over",
    "before {name} goes on leave",
    "ahead of the {event}",
    "the night before",
    "each payday",
    "after the holidays",
    "before term starts",
    "by the end of the sprint",
    "the day after each {event}",
]
TRAP_HEADS = [
    "{Weekday} {event} prep:",
    "Re the {Month} {event}:",
    "For the weekend project,",
    "{Month} newsletter:",
    "For the {Weekday} club,",
    "Night shift notes:",
    "{Season} wardrobe:",
    "For the annual report,",
    "Daily standup:",
]


def cased(rng, word):
    return word.capitalize() if rng.random() < 0.5 else word


def weekday(rng):
    name = rng.choice(list(WEEKDAYS))
    return cased(rng, rng.choice(WEEKDAYS[name]) if rng.random() < 0.2 else name)


def month(rng):
    name = rng.choice(list(MONTHS))
    return cased(rng, MONTHS[name] if rng.random() < 0.2 else name)


def ordinal(rng):
    day = rng.randint(1, 31)
    suffix = "th" if 10 < day < 14 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def day(rng):
    return rng.choice([f"the {ordinal(rng)}", ordinal(rng)])


def date(rng):
    number = rng.randint(1, 28)
    return rng.choice([f"{number}/{rng.randint(1, 12)}", f"{number}/{rng.randint(1, 12):02d}", f"{number} {month(rng)}", f"{ordinal(rng)} {month(rng)}", f"{month(rng)} {ordinal(rng)}", f"the {ordinal(rng)} of {month(rng)}"])


def span(rng, units=UNITS):
    unit = rng.choice(units)
    if rng.random() < 0.1:
        return "a fortnight"
    if rng.random() < 0.12:
        return f"{rng.choice(['a couple of', 'a few', 'the next few', 'the next couple of'])} {unit}s"
    if rng.random() < 0.15:
        return f"{rng.choice(LARGE_COUNTS)} {rng.choice(['hour', 'day', 'month']) if unit == 'year' else unit}s"
    if rng.random() < 0.25:
        return rng.choice([f"a {unit}", f"1 {unit}", f"one {unit}"])
    count = rng.choice(list(NUMBERS))
    return f"{count if rng.random() < 0.7 else NUMBERS[count]} {unit}s"


def season(rng):
    return cased(rng, rng.choice(SEASONS)) if rng.random() < 0.5 else rng.choice(OCCASIONS)


def event(rng):
    return rng.choice(EVENTS)


def occasion(rng):
    return rng.choice([f"the {event(rng)} {rng.choice(['on ' + weekday(rng), 'on ' + day(rng), 'on ' + date(rng), 'in ' + month(rng)])}", f"{weekday(rng)}'s {event(rng)}"])


def happening(rng):
    return f"{rng.choice(CLAUSES)} {rng.choice(['on ' + day(rng), 'on ' + weekday(rng), 'in ' + month(rng)])}"


def anchored(rng):
    return occasion(rng) if rng.random() < 0.6 else happening(rng)


def moment(rng):
    return rng.choice([weekday(rng), f"next {weekday(rng)}", day(rng), date(rng), "tomorrow", "next week", "next month", month(rng)])


def due_phrase(rng):
    return rng.choice(
        [
            lambda: rng.choice(["tomorrow", "today", "tonight", "tomorrow morning", "this afternoon", "this evening", "this weekend", "next week", "next month", "this week", "tmrw"]),
            lambda: f"{rng.choice(['by', 'on', 'before', 'next', 'this', 'by next'])} {weekday(rng)}",
            lambda: weekday(rng),
            lambda: f"{weekday(rng)} {rng.choice(['morning', 'afternoon', 'evening', 'night'])}",
            lambda: f"{rng.choice(['by', 'on', 'before'])} {day(rng)}",
            lambda: f"{rng.choice(['by', 'on', 'before'])} {date(rng)}",
            lambda: date(rng),
            lambda: f"{rng.choice(['in', 'before', 'by the end of', 'by end of', 'by mid', 'end of'])} {month(rng)}",
            lambda: f"{rng.choice(['by', 'before', 'at'])} the end of the {rng.choice(['week', 'month', 'year'])}",
            lambda: rng.choice(["by tomorrow", "by tonight", "before the weekend", "by next week", "by eod", "by eow", "by eom", "first thing tomorrow", "over the weekend"]),
            lambda: f"{rng.choice(['in', 'within'])} {span(rng, UNITS[:3])}",
            lambda: f"at {rng.choice(TIMES)} {rng.choice(['tomorrow', 'on ' + weekday(rng), weekday(rng), 'today'])}",
            lambda: f"{rng.choice(['tomorrow', weekday(rng), 'on ' + weekday(rng)])} at {rng.choice(TIMES)}",
            lambda: f"a week on {weekday(rng)}",
            lambda: f"for {moment(rng)}",
            lambda: f"{rng.choice(['by', 'before', 'by the', 'before the', 'in time for', 'this', 'next'])} {season(rng)}",
            lambda: f"by the end of the {rng.choice(['quarter', 'day'] + SEASONS)}",
            lambda: f"{rng.choice(['by', 'before', 'at'])} {rng.choice(TIMES + ['4pm', '3pm', '11am', 'lunchtime', 'lunch', 'midday', 'midnight'])}",
            lambda: rng.choice(["by lunchtime tomorrow", "later today", "in the morning", "by close of play", "by end of play", "asap today", "eow", "eod", "first thing"]),
            lambda: f"{rng.choice(['by close of play', 'first thing', 'by lunchtime', 'early', 'late'])} {weekday(rng)}",
            lambda: f"{rng.choice(['in early', 'in mid', 'in late', 'early', 'late', 'mid'])} {month(rng)}",
            lambda: f"{rng.choice(['early', 'late', 'later', 'sometime'])} {rng.choice(['next week', 'next month', 'this week', 'this month'])}",
            lambda: f"{rng.choice(['before', 'by', 'ahead of', 'in time for'])} {occasion(rng)}",
            lambda: f"{rng.choice(['before', 'by the time'])} {happening(rng)}",
            lambda: f"the {rng.choice(['day', 'night', 'week', 'morning', 'evening'])} before {anchored(rng)}",
            lambda: f"{rng.choice([2, 12, 24, 48, 72])} hours before {anchored(rng)}",
            lambda: f"the following {rng.choice([weekday(rng), 'week', 'month'])}",
            lambda: f"{weekday(rng)} week",
            lambda: f"{rng.choice(['deadline', 'due', 'due by', 'due on'])} {moment(rng)}",
            lambda: f"between {rng.randint(7, 11)} and {rng.randint(12, 18)} on {weekday(rng)}",
        ]
    )()


def start_phrase(rng):
    return rng.choice(
        [
            lambda: f"from {moment(rng)}",
            lambda: f"starting {moment(rng)}",
            lambda: f"not before {moment(rng)}",
            lambda: f"not until {moment(rng)}",
            lambda: f"after {day(rng)}",
            lambda: f"from {moment(rng)} onwards",
            lambda: f"starting from {moment(rng)}",
            lambda: f"{rng.choice(['from', 'from next', 'starting', 'not before', 'after', 'from the', 'after the'])} {season(rng)}",
            lambda: f"after the {event(rng)} {rng.choice(['in ' + month(rng), 'on ' + day(rng), 'on ' + weekday(rng)])}",
        ]
    )()


def every_phrase(rng):
    return rng.choice(
        [
            lambda: rng.choice(["daily", "weekly", "monthly", "yearly", "annually", "fortnightly", "quarterly"]),
            lambda: f"{rng.choice(['every', 'each'])} {rng.choice(['day', 'morning', 'evening', 'night', 'week', 'month', 'year', 'weekday', 'weekend'])}",
            lambda: f"{rng.choice(['every', 'each', 'every other'])} {weekday(rng)}",
            lambda: f"every {weekday(rng)} and {weekday(rng)}",
            lambda: f"every {weekday(rng)} {rng.choice(['morning', 'evening', 'night'])}",
            lambda: f"on {weekday(rng)}s",
            lambda: f"every {span(rng).removeprefix('a ').removeprefix('1 ').removeprefix('one ')}",
            lambda: f"every other {rng.choice(['day', 'week', 'month'])}",
            lambda: f"{rng.choice(['once', 'twice'])} a {rng.choice(['day', 'week', 'month', 'year'])}",
            lambda: f"on {day(rng)} of {rng.choice(['every', 'each'])} month",
            lambda: f"{rng.choice(['on the last day', 'at the end', 'at the start', 'on the first'])} of {rng.choice(['every', 'each'])} month",
            lambda: f"every year on {date(rng)}",
            lambda: f"every {month(rng)}",
            lambda: f"every {rng.choice(LARGE_COUNTS)} {rng.choice(['days', 'hours', 'weeks'])}",
            lambda: f"every {rng.choice(['few', 'couple of'])} {rng.choice(UNITS)}s",
            lambda: f"{rng.choice(['every', 'each'])} {rng.choice(['quarter', 'fortnight'] + SEASONS)}",
            lambda: f"{rng.choice(['once', 'twice'])} a {rng.choice(['quarter', 'fortnight'])}",
            lambda: f"{rng.choice(['three', 'four', 'five', '3', '4', '5'])} times a {rng.choice(['day', 'week', 'month', 'year'])}",
            lambda: f"on {weekday(rng)} {rng.choice(PARTS)}s",
            lambda: f"on the {rng.choice(['first', 'last', '1st', '15th', ordinal(rng)])} of {rng.choice(['each', 'every', 'the'])} month",
            lambda: f"{rng.choice(['on the ', ''])}{rng.choice(['first', 'second', 'third', 'last'])} {weekday(rng)} of {rng.choice(['the', 'each', 'every'])} month",
            lambda: f"every {rng.choice(['second', 'third', 'first', 'last'])} {weekday(rng)}",
            lambda: f"alternate {weekday(rng)}s",
            lambda: rng.choice(["weekdays", "at weekends", "every weekday morning", "nightly", "hourly"]),
        ]
    )()


def after_phrase(rng):
    return rng.choice(
        [
            lambda: f"{span(rng)} after {rng.choice(['the last one', 'the last time', 'each time', 'it was last done', 'I last did it', 'finishing'])}",
            lambda: f"every {span(rng).removeprefix('a ').removeprefix('1 ').removeprefix('one ')} {rng.choice(['since the last time', 'from when it was last done', 'after the last one'])}",
            lambda: f"again {span(rng)} after it's done",
            lambda: f"{span(rng)} {rng.choice(['after', 'since', 'from'])} the {rng.choice(['last', 'previous'])} {rng.choice(LAST_THINGS)}",
        ]
    )()


def filled(rng, template):
    return template.format(name=rng.choice(NAMES), Weekday=rng.choice(list(WEEKDAYS)).capitalize(), Month=rng.choice(list(MONTHS)).capitalize(), Season=rng.choice(SEASONS).capitalize(), event=rng.choice(EVENTS))


def tail(rng, trap):
    return filled(rng, rng.choice(TRAP_TAILS if trap else TAILS))


def sentence_start(text):
    return text[0].upper() + text[1:]


def mid_sentence(text):
    return text[0].lower() + text[1:] if text[1:2].islower() else text


def phrases(rng):
    kind = rng.choices(["none", DUE, "every", "after", START, "both"], weights=[25, 38, 16, 6, 10, 5])[0]
    if kind == "none":
        return [], ""
    if kind == DUE:
        return [(due_phrase(rng), DUE)], ""
    if kind == START:
        return [(start_phrase(rng), START)], ""
    if kind == "both":
        return [(start_phrase(rng), START), (rng.choice(["by", "before", "due"]) + " " + moment(rng), DUE)], ""
    return [((every_phrase if kind == "every" else after_phrase)(rng), RECUR)], kind


def layout(rng, core, found):
    core = core.rstrip(". ")
    extra = [(tail(rng, rng.random() < 0.6), NOTHING)] if rng.random() < (0.25 if found else 0.4) else []
    where = rng.choices(["end", "start", "middle"], weights=[70, 12, 18])[0] if found else "none"
    head = [(filled(rng, rng.choice(TRAP_HEADS)), NOTHING)] if where != "start" and rng.random() < 0.08 else []
    if head:
        core = mid_sentence(core)
    if not found:
        return where, head + [(core, NOTHING)] + extra
    first, rest = found[0], found[1:]
    if where == "start":
        opener = sentence_start(first[0]) + ("," if rng.random() < 0.3 else "")
        return where, [(opener, first[1]), (mid_sentence(core), NOTHING)] + extra + rest
    if where == "middle":
        extra = extra or [(tail(rng, rng.random() < 0.6), NOTHING)]
        return where, head + [(core, NOTHING), first] + extra + rest
    return where, head + [(core, NOTHING)] + extra + [first] + rest


def compose(row, rng):
    found, recur_kind = phrases(rng)
    where, segments = layout(rng, row["task"], found)
    words, tags = [], []
    for text, tag in segments:
        for word in text.split():
            words.append(word)
            tags.append(tag)
    return {"task": " ".join(words), "words": words, "tags": tags, "recur_kind": recur_kind, "layout": where, **labels(row)}


def labels(row):
    return {name: row.get(name) for name in ("difficulty", "priority", "minutes")}


def tagged(row):
    task = row["task"]
    spans = []
    marked = [field for field in FIELDS if row.get(field)]
    unresolvable = bool(row.get("vague")) and len(marked) == 1
    for field, tag in FIELDS.items():
        phrase = row.get(field) or ""
        if phrase and not unresolvable:
            start = task.find(phrase)
            assert start >= 0, f"{phrase!r} is not in {task!r}"
            spans.append((start, start + len(phrase), tag))
    words, tags = [], []
    for match in re.finditer(r"\S+", task):
        inside = [tag for start, end, tag in spans if match.start() < end and start < match.end()]
        assert len(inside) < 2, f"two phrases share {match.group()!r} in {task!r}"
        words.append(match.group())
        tags.append(inside[0] if inside else NOTHING)
    return {"task": task, "words": words, "tags": tags, "recur_kind": "" if unresolvable else row["recur_kind"], "layout": row.get("group", "free"), "vague": bool(row.get("vague")) and not unresolvable, **labels(row)}


def split_cores(cores, rng):
    order = list(range(len(cores)))
    rng.shuffle(order)
    tenth = len(order) // 10
    return {"test": order[:tenth], "val": order[tenth : 2 * tenth], "train": order[2 * tenth :]}


def written_split(rows, rng, copies):
    rows = [row for row in map(tagged, rows) if not row["vague"]]
    rng.shuffle(rows)
    tenth = len(rows) // 10
    return rows[tenth:] * copies, rows[:tenth]


def write(path, records):
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    tags = Counter(tag for record in records for tag in set(record["tags"]) - {NOTHING})
    print(f"{path.name}: {len(records)} sentences, layouts {dict(Counter(record['layout'] for record in records))}, sentences with a tag {dict(tags)}")


def read(path):
    return [json.loads(line) for line in path.open()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="build tagged todo sentences: time phrases from a grammar joined to date-free tasks, split by task, plus the written sentences as held-out sets")
    parser.add_argument("--labelled", type=Path, required=True, help="labelled tasks, kind cores or free")
    parser.add_argument("--hard", type=Path, help="written hard sentences with their phrases marked")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=8, help="composed sentences per date-free task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--written", type=Path, nargs="+", default=[], help="files of written sentences with their phrases marked; each file is split on its own, nine tenths into train and one tenth kept as written-dev, written-dev-2 and so on, so adding a file never moves a sentence of an earlier one")
    parser.add_argument("--written-copies", type=int, default=1, help="times each written training sentence is repeated")
    parser.add_argument("--composed-only", action="store_true", help="write only the composed splits and leave the written sets as they are, so their split never changes with the grammar")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = read(args.labelled)
    cores = [row for row in rows if row["kind"] == "cores"]
    free = [tagged(row) for row in rows if row["kind"] == "free"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = [written_split(read(path), random.Random(args.seed), args.written_copies) for path in args.written]
    added = [row for kept, _ in splits for row in kept]
    for name, indices in split_cores(cores, rng).items():
        composed = [{**compose(cores[index], rng), "core": index} for index in indices for _ in range(args.variants)]
        write(args.output_dir / f"{name}.jsonl", composed + added if name == "train" else composed)
    for number, (_, held_out) in enumerate(splits, start=1):
        write(args.output_dir / ("written-dev.jsonl" if number == 1 else f"written-dev-{number}.jsonl"), held_out)
    rng.shuffle(free)
    if not args.composed_only:
        write(args.output_dir / "free-dev.jsonl", free[: len(free) // 2])
        write(args.output_dir / "free-test.jsonl", free[len(free) // 2 :])
    if args.hard and not args.composed_only:
        write(args.output_dir / "hard.jsonl", [tagged(row) for row in read(args.hard)])
