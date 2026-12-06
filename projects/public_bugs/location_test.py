from projects.pr_reviews.context import with_diff
from projects.pr_reviews.generator import frame
from projects.public_bugs.location import location_reward, quoted_lines, unit

CODE = [
    "function total(items, rate) {",
    "  let sum = 0;",
    "  for (const item of items) {",
    "    sum += item.price * rate;",
    "  }",
    "",
    "  return sum > LIMIT ? LIMIT : sum;",
    "}",
]


def answer(found, verdict="break", trace="reasoning"):
    return f"{trace}\n\nVerdict: {verdict}\n\n{found}"


def test_unit_reads_the_function_whether_or_not_the_prompt_numbers_it():
    source = "\n".join(CODE)
    seen = set()
    for seed in range(40):
        prompt = with_diff(frame(source, 99, "src/total.ts", seed), "@@ -1 +1 @@\n-a\n+b")
        first, code = unit(prompt)
        assert code == CODE
        assert first in (None, 100)
        seen.add((first, prompt.startswith("### ")))
    assert len(seen) == 4


def test_unit_does_not_take_code_that_happens_to_be_numbers_as_numbering():
    assert unit("  7\n  9\n  8") == (None, ["  7", "  9", "  8"])


def test_a_quoted_part_of_a_line_gives_that_line():
    assert quoted_lines(CODE, answer("The product is wrong: `item.price * rate`.")) == {3}


def test_spacing_differences_do_not_hide_a_quote():
    assert quoted_lines(CODE, answer("`sum+=item.price*rate;`")) == {3}


def test_a_quote_over_several_lines_gives_each_line_it_covers():
    assert quoted_lines(CODE, answer("```ts\nfor (const item of items) {\n  sum += item.price * rate;\n```")) == {2, 3}
    assert quoted_lines(CODE, answer("`} return sum > LIMIT`")) == {4, 6}


def test_a_quote_found_in_several_places_gives_all_of_them():
    code = ["a = load(key);", "b = other;", "c = load(key);"]
    assert quoted_lines(code, answer("`load(key)`")) == {0, 2}


def test_short_quotes_and_quotes_not_in_the_code_give_nothing():
    assert quoted_lines(CODE, answer("`sum` is wrong, see `somethingElse(entirely)`")) == set()


def test_only_quotes_after_the_verdict_count():
    assert quoted_lines(CODE, answer("`return sum > LIMIT`", trace="first `let sum = 0;` is set")) == {6}


def test_the_reward_is_one_for_quoting_only_the_fixed_line():
    assert location_reward(CODE, answer("`item.price * rate`"), [3], "real") == 1.0


def test_the_reward_is_shared_out_over_every_line_quoted():
    assert location_reward(CODE, answer("`item.price * rate` and `let sum = 0;` and `return sum > LIMIT`"), [3], "real") == 1 / 3


def test_any_of_several_fixed_lines_counts():
    assert location_reward(CODE, answer("`return sum > LIMIT`"), [3, 6], "real") == 1.0


def test_the_reward_is_nothing_for_the_wrong_line_no_quote_or_no_break():
    assert location_reward(CODE, answer("`let sum = 0;`"), [3], "real") == 0.0
    assert location_reward(CODE, answer("the rate is applied wrongly"), [3], "real") == 0.0
    assert location_reward(CODE, answer("`item.price * rate`", verdict="no break"), [3], "real") == 0.0
    assert location_reward(CODE, "no verdict but `item.price * rate`", [3], "real") == 0.0


def test_a_clean_function_pays_only_for_no_break():
    assert location_reward(CODE, answer("", verdict="no break"), [], "clean") == 1.0
    assert location_reward(CODE, answer("`item.price * rate`"), [], "clean") == 0.0
    assert location_reward(CODE, "no verdict", [], "clean") == 0.0
