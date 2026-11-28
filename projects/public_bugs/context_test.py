from projects.public_bugs.context import (
    CALLERS_TITLE,
    DEFINITIONS_TITLE,
    changed_first,
    declared,
    mentions,
    own_name,
    trimmed,
    used_names,
    with_context,
    with_sentence,
)
from projects.pr_reviews.traces import SYSTEM


def test_used_names_are_calls_types_and_values_not_locals():
    unit = "function total(items: Item[], rate) {\n  const sum = addAll(items, LIMIT);\n  return applyRate(sum, rate) + items.length;\n}"
    assert used_names(unit, "ts") == [("total", "value", None), ("Item", "type", None), ("addAll", "call", None), ("LIMIT", "value", None), ("applyRate", "call", None)]


def test_used_names_leave_out_comments_and_strings():
    unit = 'function f() {\n  // callHidden()\n  return "callQuoted()" + callReal();\n}'
    assert ("callReal", "call", None) in used_names(unit, "ts")
    assert not any(name in ("callHidden", "callQuoted") for name, _, _ in used_names(unit, "ts"))


def test_used_names_skip_members_of_locals_and_built_ins():
    unit = "function f(list) {\n  list.push(Math.max(1, 2));\n  return util.merge(this.load(), list.length);\n}"
    assert [use for use in used_names(unit, "ts") if use[1] == "call"] == [("merge", "call", None), ("load", "call", None)]


def test_used_names_in_c_sharp():
    unit = "public int Total(Order order)\n{\n    var sum = Calculator.AddAll(order.Lines);\n    order.Close();\n    return Round(sum) + this.Fee();\n}"
    assert used_names(unit, "cs") == [("Order", "type", None), ("Calculator", "type", None), ("AddAll", "call", "Calculator"), ("Round", "call", None), ("Fee", "call", None)]


def test_own_name_of_a_function_a_method_and_a_type():
    assert own_name("export async function loadUser(id) {") == "loadUser"
    assert own_name("    public override Task<int> CountAsync(string key)\n    {") == "CountAsync"
    assert own_name("export interface ParsePayload<T = unknown> {") == "ParsePayload"
    assert own_name("const handle = async (request) => {") == "handle"


def test_names_on_added_diff_lines_come_first():
    prompt = "code\n\n### Changes to this file in the pull request\n```diff\n@@ -1 +1,2 @@\n keep(alpha)\n-gone(beta)\n+added(gamma)\n```"
    uses = [(name, "call", None) for name in ("alpha", "beta", "gamma")]
    assert [name for name, _, _ in changed_first(uses, prompt)] == ["gamma", "alpha", "beta"]


def test_declared_finds_functions_types_and_top_level_constants():
    text = "export function parse(a) {\n  return a;\n}\nexport const parser = make();\nclass Box {\n  parse() {\n    const parser = 1;\n  }\n}"
    assert declared(text, "parse", "ts") == [(0, 2), (5, 7)]
    assert declared(text, "parser", "ts") == [(3, 3)]
    assert declared(text, "Box", "ts") == [(4, 8)]


def test_declared_ignores_calls():
    assert declared("function f() {\n  parse(1);\n}", "parse", "ts") == []


def test_declared_in_c_sharp():
    text = "class Clock\n{\n    public int Now { get; }\n    public void Tick()\n    {\n        Tick();\n    }\n}"
    assert declared(text, "Tick", "cs") == [(3, 6)]
    assert declared(text, "Tick", "cs", "type") == []
    assert declared(text, "Now", "cs") == [(2, 2)]
    assert declared(text, "Clock", "cs") == [(0, 7)]


def test_mentions_skip_tests_imports_and_the_function_itself():
    lines = [
        "src/a.ts:5:  run(job)",
        "src/a.ts:40:  run(other)",
        "src/a.test.ts:3:run(job)",
        "src/b.ts:1:import { run } from './a'",
        "lib/c.ts:9:run()",
    ]
    assert mentions(lines, "src/a.ts", (3, 6)) == [("src/a.ts", 39), ("lib/c.ts", 8)]


def test_mentions_prefer_the_nearest_directory():
    lines = ["other/x.ts:2:run()", "src/deep/y.ts:2:run()", "src/z.ts:2:run()"]
    assert [file for file, _ in mentions(lines, "src/deep/a.ts", (10, 12))] == ["src/deep/y.ts", "src/z.ts", "other/x.ts"]


def test_trimmed_cuts_at_a_line_and_marks_it():
    assert trimmed("aaaa\nbbbb\ncccc", limit=10) == "aaaa\nbbbb\n..."
    assert trimmed("aaaa", limit=10) == "aaaa"


def test_with_context_adds_both_sections_after_the_prompt():
    result = with_context("PROMPT", [("a.ts:1", "def")], [("b.ts:9", "call")])
    assert result.startswith("PROMPT\n\n### " + DEFINITIONS_TITLE)
    assert result.index(DEFINITIONS_TITLE) < result.index("#### a.ts:1") < result.index(CALLERS_TITLE) < result.index("#### b.ts:9")


def test_with_context_leaves_out_an_empty_section():
    assert with_context("PROMPT", [], []) == "PROMPT"
    assert DEFINITIONS_TITLE not in with_context("PROMPT", [], [("b.ts:9", "call")])


def test_with_context_stays_inside_the_budget():
    blocks = [(f"a.ts:{n}", "x" * 100) for n in range(50)]
    assert len(with_context("", blocks, blocks, budget=1000)) <= 1000 + 2 * len("\n\n### " + CALLERS_TITLE + "\n")


def test_with_sentence_keeps_the_rest_of_the_system_prompt():
    system = with_sentence(SYSTEM)
    assert DEFINITIONS_TITLE in system and CALLERS_TITLE in system
    assert system.startswith(SYSTEM[:60]) and system.endswith(SYSTEM[-60:])


def test_with_context_shows_a_repeated_block_once():
    assert with_context("", [("a/x.ts:1", "same"), ("b/x.ts:1", "same")], []).count("same") == 1
