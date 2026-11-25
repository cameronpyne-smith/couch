from projects.public_bugs.minimal_pairs import code_only, fix_lines, not_reviewable, old_lines, parts, signature


def test_fix_lines_are_the_added_lines():
    assert fix_lines(["@@ -10,2 +10,3 @@\n keep\n+added\n keep"]) == [11]


def test_fix_lines_fall_back_to_the_hunk_start_when_the_fix_only_removes():
    assert fix_lines(["@@ -3,2 +7,1 @@\n keep\n-gone"]) == [7]


def test_signature_ignores_indentation():
    assert signature("    def f(a):\n        return a") == signature("def f(a):\n    return a + 1")


def test_parts_measures_function_and_diff_separately():
    assert parts("abcd\n\n### Changes to this file in the pull request\n```diff\nxy\n```") == (4, 14)


def test_old_lines_cover_the_old_side_of_each_hunk():
    assert old_lines(["@@ -3,2 +7,1 @@\n keep\n-gone", "@@ -20 +19,2 @@\n+new\n keep"]) == [3, 4, 20]


def test_code_only_ignores_comments_and_spacing():
    before = "int F(int a)\n{\n    // adds one\n    return a + 1;\n}"
    after = "int F(int a)\n{\n    /// <summary>adds one to a</summary>\n    return a + 1; /* done */\n\n}"
    assert code_only(before, "cs") == code_only(after, "cs")


def test_code_only_sees_a_changed_statement():
    assert code_only("function f(a) {\n  return a + 1;\n}", "ts") != code_only("function f(a) {\n  return a + 2;\n}", "ts")


def test_code_only_keeps_slashes_inside_a_string():
    assert code_only('function f() {\n  return "http://a";\n}', "ts") != code_only('function f() {\n  return "http://b";\n}', "ts")


def test_locale_and_playground_files_are_not_reviewable():
    assert not_reviewable({"path": "packages/zod/src/v4/locales/nl.ts"})
    assert not_reviewable({"path": "play.ts"})
    assert not_reviewable({"path": "scripts/version.ts"})
    assert not not_reviewable({"path": "packages/browser-playwright/src/playwright.ts"})
