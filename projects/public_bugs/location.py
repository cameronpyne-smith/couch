import re

from finetune.verdict import parse_verdict
from projects.pr_reviews.traces import BREAK, NO_BREAK, VERDICT

DIFF_HEADING = "\n\n### Changes to this file in the pull request"
NUMBERED = re.compile(r"^ *(\d+)(?: {3}(.*))?$")
FENCED = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
INLINE = re.compile(r"`([^`\n]+)`")
MIN_QUOTE_CHARS = 8


def unit(prompt):
    lines = prompt.split(DIFF_HEADING)[0].split("\n")
    if lines[0].startswith("### "):
        lines = lines[1:]
    matches = [NUMBERED.match(line) for line in lines]
    if all(matches):
        numbers = [int(m.group(1)) for m in matches]
        if numbers == list(range(numbers[0], numbers[0] + len(numbers))):
            return numbers[0], [m.group(2) or "" for m in matches]
    return None, lines


def squash(text):
    return "".join(text.split())


def finding(answer):
    return answer.split(VERDICT, 1)[-1]


def snippets(text):
    return FENCED.findall(text) + INLINE.findall(FENCED.sub("", text))


def quoted_lines(code, answer):
    owners = [index for index, line in enumerate(code) for _ in squash(line)]
    text = "".join(squash(line) for line in code)
    found = set()
    for snippet in snippets(finding(answer)):
        wanted = squash(snippet)
        if len(wanted) < MIN_QUOTE_CHARS:
            continue
        at = text.find(wanted)
        while at != -1:
            found.update(owners[at : at + len(wanted)])
            at = text.find(wanted, at + 1)
    return found


def location_reward(code, answer, fix_lines, kind):
    verdict = parse_verdict(answer, VERDICT, (BREAK, NO_BREAK))
    if kind == "clean":
        return float(verdict == NO_BREAK)
    if verdict != BREAK:
        return 0.0
    quoted = quoted_lines(code, answer)
    return 1 / len(quoted) if quoted & set(fix_lines) else 0.0
