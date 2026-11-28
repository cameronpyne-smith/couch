import argparse
import re
import statistics
import subprocess
from pathlib import Path

from projects.pr_reviews.dataset import LANGUAGES, PARSERS, enclosing_function, render, write_jsonl
from projects.public_bugs.dataset import DATA, git, load, show
from projects.public_bugs.minimal_pairs import PAIRS

CONTEXT = DATA / "minimal-pairs-context"
BUDGET = 6000
MAX_BLOCK_CHARS = 1200
MAX_DECLARING_FILES = 3
MAX_BLOCKS_PER_NAME = 3
MAX_CANDIDATE_FILES = 20
MAX_CALLERS = 6
MAX_CALLERS_PER_FILE = 2
CALLER_MARGIN = 3
MIN_NAME_CHARS = 3
DIFF_MARK = "\n\n### Changes to this file in the pull request\n"
DEFINITIONS_TITLE = "Definitions used by this function"
CALLERS_TITLE = "Callers of this function"
DIFF_SENTENCE = "then the pull request's changes to its file as a unified diff. "
CONTEXT_SENTENCE = (
    "After the diff there may be two more sections fetched from the repository at this commit: "
    f"`### {DEFINITIONS_TITLE}`, the functions and types this function uses, and `### {CALLERS_TITLE}`, places where it is used. "
    "Use them to check what the function can rely on and what its callers expect; the break, if there is one, must be in the function shown first. "
)
GLOBS = {"cs": ("*.cs",), "ts": ("*.ts", "*.tsx", "*.js", "*.mjs")}
TESTS = re.compile(r"(^|/)(tests?|__tests__|specs?|e2e|playground|samples?|examples?|docs?|benchmarks?)(/|$)|(^|/)[^/]*\.(Tests?|Benchmarks?|Examples?)(/|$)|\.(test|spec)\.|(Tests?|Benchmarks?)\.cs$|\.d\.ts$", re.IGNORECASE)
IMPORT = re.compile(r"^\s*(import\b|using\b|export\s*\{|export\s*\*)")
IDENTIFIERS = ("identifier", "property_identifier", "type_identifier", "shorthand_property_identifier")
LOCALS = {
    "variable_declarator": "name",
    "parameter": "name",
    "required_parameter": "pattern",
    "optional_parameter": "pattern",
    "catch_declaration": "name",
    "catch_clause": "parameter",
    "foreach_statement": "left",
    "for_in_statement": "left",
    "declaration_pattern": "name",
    "single_variable_designation": "name",
}
TYPE, CALL, VALUE = "type", "call", "value"
KINDS = {
    "cs": {
        TYPE: ("class_declaration", "struct_declaration", "interface_declaration", "enum_declaration", "record_declaration", "delegate_declaration"),
        CALL: ("method_declaration", "local_function_statement"),
        None: ("property_declaration",),
    },
    "ts": {
        TYPE: ("class_declaration", "abstract_class_declaration", "interface_declaration", "type_alias_declaration", "enum_declaration"),
        CALL: ("function_declaration", "generator_function_declaration", "method_definition", "variable_declarator", "public_field_definition"),
        VALUE: ("function_declaration", "generator_function_declaration", "variable_declarator"),
    },
}
VALUE_ONLY = ("variable_declarator", "public_field_definition")
FUNCTION_VALUES = ("arrow_function", "function_expression")
WRAPPERS = ("lexical_declaration", "variable_declaration", "export_statement")
SELF = ("this", "this_expression", "base", "base_expression", "super")
TYPE_FIELDS = ("type", "returns")
TYPE_PARENTS = ("type_argument_list", "base_list", "nullable_type", "array_type")
GLOBALS = {
    "Math", "Object", "Array", "JSON", "Promise", "Number", "String", "Boolean", "Reflect", "Symbol", "Date", "Set", "Map", "WeakMap", "WeakSet",
    "RegExp", "Error", "console", "globalThis", "window", "document", "process", "Buffer", "BigInt", "Intl", "Proxy",
}
OWN_TYPE = re.compile(r"\b(?:class|interface|type|enum|struct|record|function\*?)\s+([A-Za-z_$][\w$]*)")
OWN_CALLABLE = re.compile(r"([A-Za-z_$][\w$]*)\s*(?:<[^<>()]*>)?\s*(?:=\s*(?:async\s*)?)?\(")
NOT_A_NAME = {"if", "for", "foreach", "while", "switch", "catch", "return", "new", "function", "async", "await", "using", "lock"}


def parser_for(language):
    return PARSERS["ts" if language == "svelte" else language]


def leaves(node, kinds):
    found = []
    nodes = [node]
    while nodes:
        current = nodes.pop()
        if current.type in kinds:
            found.append(current)
        nodes.extend(reversed(current.children))
    return found


def local_names(root):
    local = set()
    for node in leaves(root, LOCALS):
        target = node.child_by_field_name(LOCALS[node.type])
        if target is not None:
            local.update(leaf.text.decode() for leaf in leaves(target, IDENTIFIERS))
    return local


def field_of(node):
    parent = node.parent
    if parent is None:
        return None
    for index, child in enumerate(parent.children):
        if child.id == node.id:
            return parent.field_name_for_child(index)
    return None


def receiver_of(access, field, local):
    receiver = access.child_by_field_name(field)
    if receiver is None:
        return None
    if receiver.type in SELF:
        return ""
    name = receiver.text.decode()
    if receiver.type != "identifier" or name in local or name in GLOBALS:
        return None
    return name


def use_in_ts(leaf, local):
    name = leaf.text.decode()
    parent = leaf.parent
    field = field_of(leaf)
    if leaf.type == "type_identifier":
        return name, TYPE, None
    if leaf.type == "identifier" and name not in local:
        if parent.type == "new_expression" and field == "constructor":
            return name, TYPE, None
        if parent.type == "call_expression" and field == "function":
            return name, CALL, None
        if parent.type != "member_expression" or field == "object":
            return name, VALUE, None
    if leaf.type == "property_identifier" and parent.type == "member_expression" and field == "property":
        if parent.parent.type == "call_expression" and field_of(parent) == "function" and receiver_of(parent, "object", local) is not None:
            return name, CALL, None
    return None


def use_in_cs(leaf, local):
    name = leaf.text.decode()
    if leaf.type != "identifier":
        return None
    node = leaf
    while node.parent is not None and node.parent.type == "generic_name":
        node = node.parent
    parent = node.parent
    field = field_of(node)
    if parent is None:
        return None
    if field in TYPE_FIELDS or parent.type in TYPE_PARENTS:
        return name, TYPE, None
    if parent.type == "invocation_expression" and field == "function":
        return (name, CALL, None) if name not in local else None
    if parent.type == "member_access_expression":
        if field == "expression":
            return (name, TYPE, None) if name[0].isupper() and name not in local else None
        if parent.parent.type == "invocation_expression" and field_of(parent) == "function":
            receiver = receiver_of(parent, "expression", local)
            if receiver == "":
                return name, CALL, None
            if receiver and receiver[0].isupper():
                return name, CALL, receiver
    return None


def used_names(unit, language):
    root = parser_for(language).parse(unit.encode()).root_node
    local = local_names(root)
    read = use_in_cs if language == "cs" else use_in_ts
    uses = []
    for leaf in leaves(root, IDENTIFIERS):
        use = read(leaf, local)
        if use is not None and len(use[0]) >= MIN_NAME_CHARS and use not in uses:
            uses.append(use)
    return uses


def own_name(unit):
    head = " ".join(unit.split("\n")[:3])
    match = OWN_TYPE.search(head) or OWN_CALLABLE.search(head)
    return match.group(1) if match and match.group(1) not in NOT_A_NAME else None


def changed_first(names, prompt):
    diff = prompt.partition(DIFF_MARK)[2]
    added = "\n".join(line[1:] for line in diff.split("\n") if line.startswith("+"))
    on_change = [use for use in names if re.search(rf"(?<![\w$]){re.escape(use[0])}(?![\w$])", added)]
    return on_change + [use for use in names if use not in on_change]


def is_top_level(node):
    parent = node.parent
    while parent is not None and parent.type in WRAPPERS:
        parent = parent.parent
    return parent is not None and parent.type == "program"


def node_types(language, kind):
    kinds = KINDS[language]
    return kinds[kind] if kind else tuple({node for nodes in kinds.values() for node in nodes})


def declares(node, name):
    named = node.child_by_field_name("name")
    if named is None or named.text.decode() != name:
        return False
    if node.type in VALUE_ONLY:
        value = node.child_by_field_name("value")
        return value is not None and (value.type in FUNCTION_VALUES or (node.type == "variable_declarator" and is_top_level(node)))
    return True


def declared(text, name, language, kind=None):
    root = parser_for(language).parse(text.encode()).root_node
    spans = []
    for node in leaves(root, node_types(language, kind)):
        if declares(node, name):
            while node.parent is not None and node.parent.type in WRAPPERS:
                node = node.parent
            spans.append((node.start_point.row, node.end_point.row))
    return spans


def declaration_pattern(name, language):
    n = re.escape(name)
    if language == "cs":
        return (
            rf"\b(class|struct|interface|enum|record|delegate)\s+{n}\b"
            rf"|\b(public|private|protected|internal|static|override|virtual|abstract|async|sealed|partial|extern)\b[^;=(]*\b{n}\b\s*(<[^>(]*>\s*)?[({{]?\s*$"
            rf"|\b(public|private|protected|internal|static|override|virtual|abstract|async|sealed|partial|extern)\b[^;=(]*\b{n}\b\s*(<[^>(]*>\s*)?[({{=]"
            rf"|^\s*[\w<>\[\]?.,]+\s+{n}\s*(<[^>(]*>\s*)?\([^;]*$"
        )
    return (
        rf"\b(function\*?|class|interface|type|enum|const|let|var)\s+{n}(?![\w$])"
        rf"|^\s*((export|public|private|protected|static|readonly|async|get|set|abstract|override)\s+)*\*?{n}\s*(<[^>(]*>)?\s*(\(|=\s*(async\s*)?(\(|function|<))"
    )


def is_test(path):
    return TESTS.search(path) is not None


def grep(repo, commit, flags, pattern, language):
    try:
        out = git(repo, "grep", *flags, pattern, commit, "--", *GLOBS[language])
    except subprocess.CalledProcessError:
        return []
    return [line.split(":", 1)[1] for line in out.splitlines()]


def nearness(path, other):
    shared = 0
    for a, b in zip(path.split("/")[:-1], other.split("/")[:-1]):
        if a != b:
            break
        shared += 1
    return (other != path, -shared, other)


def overlaps(span, other):
    return span[0] <= other[1] and other[0] <= span[1]


def trimmed(text, limit=MAX_BLOCK_CHARS):
    if len(text) <= limit:
        return text
    kept = []
    used = 0
    for line in text.split("\n"):
        if used + len(line) + 1 > limit and kept:
            break
        kept.append(line[:limit])
        used += len(line) + 1
    return "\n".join(kept + ["..."])


def declaring(repo, commit, name, path, language, kind=None):
    files = [f for f in grep(repo, commit, ("-l", "-P"), declaration_pattern(name, language), language) if not is_test(f)]
    if len(files) > MAX_CANDIDATE_FILES:
        return None
    found = {}
    for file in sorted(files, key=lambda f: nearness(path, f)):
        text = show(repo, commit, file)
        spans = declared(text, name, language, kind) if text is not None else []
        if spans:
            found[file] = (text, spans)
    return found if len(found) <= MAX_DECLARING_FILES else None


def members(owners, name, language):
    found = {}
    for file, (text, _) in owners.items():
        spans = declared(text, name, language, CALL)
        if spans:
            found[file] = (text, spans)
    return found


def definitions(repo, commit, use, path, span, language):
    name, kind, receiver = use
    if receiver:
        found = members(declaring(repo, commit, receiver, path, language, TYPE) or {}, name, language)
    else:
        found = declaring(repo, commit, name, path, language, kind)
    blocks = []
    for file, (text, spans) in (found or {}).items():
        for other in spans:
            if file == path and overlaps(span, other):
                continue
            blocks.append((f"{file}:{other[0] + 1}", trimmed(render(text, other, numbered=False))))
    return blocks[:MAX_BLOCKS_PER_NAME]


def mentions(lines, path, span):
    kept = []
    for entry in lines:
        file, number, text = entry.split(":", 2)
        row = int(number) - 1
        if is_test(file) or IMPORT.match(text) or (file == path and span[0] <= row <= span[1]):
            continue
        kept.append((file, row))
    kept.sort(key=lambda item: (nearness(path, item[0]), item[1]))
    chosen = []
    for file, row in kept:
        same_file = [r for f, r in chosen if f == file]
        if len(same_file) >= MAX_CALLERS_PER_FILE or any(abs(row - r) <= 2 * CALLER_MARGIN for r in same_file):
            continue
        chosen.append((file, row))
        if len(chosen) == MAX_CALLERS:
            break
    return chosen


def callers(repo, commit, name, path, span, language):
    found = declaring(repo, commit, name, path, language)
    if found is None:
        return []
    declarations = {(file, row) for file, (_, spans) in found.items() for start, end in spans for row in range(start, end + 1)}
    lines = grep(repo, commit, ("-n", "-w", "-F"), name, language)
    blocks = []
    for file, row in mentions([line for line in lines if is_mention(line, declarations)], path, span):
        text = show(repo, commit, file)
        if text is None:
            continue
        last = len(text.split("\n")) - 1
        blocks.append((f"{file}:{row + 1}", render(text, (max(row - CALLER_MARGIN, 0), min(row + CALLER_MARGIN, last)), numbered=False)))
    return blocks


def is_mention(line, declarations):
    file, number, _ = line.split(":", 2)
    return (file, int(number) - 1) not in declarations


def section(title, blocks, budget):
    kept = []
    used = 0
    texts = set()
    for label, text in blocks:
        block = f"#### {label}\n```\n{text}\n```"
        if text in texts or used + len(block) + 1 > budget:
            continue
        texts.add(text)
        kept.append(block)
        used += len(block) + 1
    return f"\n\n### {title}\n" + "\n".join(kept) if kept else ""


def with_context(prompt, definition_blocks, caller_blocks, budget=BUDGET):
    first = section(DEFINITIONS_TITLE, definition_blocks, budget // 2)
    return prompt + first + section(CALLERS_TITLE, caller_blocks, budget - len(first))


def with_sentence(system):
    assert system.count(DIFF_SENTENCE) == 1
    return system.replace(DIFF_SENTENCE, DIFF_SENTENCE + CONTEXT_SENTENCE)


def fetch(row, budget=BUDGET):
    language = LANGUAGES[Path(row["path"]).suffix]
    text = show(row["repo"], row["commit"], row["path"])
    span = enclosing_function(text, row["line"], language)
    unit = render(text, span, numbered=False)
    own = own_name(unit)
    definition_blocks = []
    names = {}
    seen = set()
    used = 0
    for use in changed_first(used_names(unit, language), row["prompt"]):
        name = use[0]
        if name == own or used >= budget // 2:
            continue
        for label, block in definitions(row["repo"], row["commit"], use, row["path"], span, "ts" if language == "svelte" else language):
            if label not in seen:
                seen.add(label)
                definition_blocks.append((label, block))
                names[label] = name
                used += len(block)
    caller_blocks = callers(row["repo"], row["commit"], own, row["path"], span, "ts" if language == "svelte" else language) if own else []
    return definition_blocks, caller_blocks, names


def add_context(row, budget=BUDGET):
    definition_blocks, caller_blocks, names = fetch(row, budget)
    prompt = with_context(row["prompt"], definition_blocks, caller_blocks, budget)
    added = prompt[len(row["prompt"]) :]
    return {
        **row,
        "system": with_sentence(row["system"]),
        "prompt": prompt,
        "context": {
            "definitions": [f"{names[label]} at {label}" for label, _ in definition_blocks if f"#### {label}\n" in added.partition(f"### {CALLERS_TITLE}")[0]],
            "callers": [label for label, _ in caller_blocks if f"#### {label}\n" in added.partition(f"### {CALLERS_TITLE}")[2]],
            "characters": len(added),
        },
    }


def describe(rows):
    buggy, fixed = rows[0::2], rows[1::2]
    pairs = len(buggy)
    for name, halves in (("buggy", buggy), ("fixed", fixed)):
        sizes = [row["context"]["characters"] for row in halves]
        print(
            f"  {name}: with a definition {sum(bool(row['context']['definitions']) for row in halves)}/{pairs}"
            f" - with a caller {sum(bool(row['context']['callers']) for row in halves)}/{pairs}"
            f" - context characters median {statistics.median(sizes):.0f} max {max(sizes)}"
        )
    longer = sum(b["context"]["characters"] > f["context"]["characters"] for b, f in zip(buggy, fixed))
    equal = sum(b["context"]["characters"] == f["context"]["characters"] for b, f in zip(buggy, fixed))
    same = sum(b["prompt"][len(b["prompt"]) - b["context"]["characters"] :] == f["prompt"][len(f["prompt"]) - f["context"]["characters"] :] for b, f in zip(buggy, fixed))
    print(f"  pairs where buggy context is longer: {longer} - equal: {equal} - shorter: {pairs - longer - equal} - identical text: {same}")


def build(split, limit=None):
    rows = load(PAIRS / f"{split}.jsonl")
    if limit:
        rows = rows[: 2 * limit]
    rows = [add_context(row) for row in rows]
    write_jsonl(CONTEXT / f"{split}.jsonl", rows)
    print(split, len(rows) // 2, "pairs")
    describe(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["val-full"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for split in args.splits:
        build(split, args.limit)
