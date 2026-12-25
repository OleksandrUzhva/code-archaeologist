"""Measure how often the search in code finds the right function, and finds it whole.

Usage: uv run --env-file .env python benchmarks/code_quality.py path/to/flask
"""

import ast
import json
import sys
from pathlib import Path

from common import REPO

from archaeologist.git_history import read_files
from archaeologist.search import search_code

QUESTIONS = Path(__file__).parent / "code_questions.json"
TOP = 5


def find_lines(source: str, name: str) -> tuple[int, int]:
    """Return the first and the last line of a function, such as flash or Flask.url_for."""
    scope: ast.AST = ast.parse(source)
    for part in name.split("."):
        # The last definition wins: the ones before it only describe types for @overload.
        scope = [node for node in ast.iter_child_nodes(scope) if getattr(node, "name", "") == part][
            -1
        ]
    first = min([scope.lineno, *(decorator.lineno for decorator in scope.decorator_list)])
    return first, scope.end_lineno


def main() -> None:
    sources = dict(read_files(sys.argv[1], ".py"))
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    found = whole = other = 0
    for question in questions:
        targets = {
            name: find_lines(sources[question["path"]], name) for name in question["functions"]
        }
        results = search_code(question["russian"], "meaning", repo=REPO)[:TOP]
        partial = complete = None
        for place, result in enumerate(results, start=1):
            if result.path != question["path"]:
                continue
            for first, last in targets.values():
                if partial is None and result.start_line <= last and result.end_line >= first:
                    partial = place
                if complete is None and result.start_line <= first and result.end_line >= last:
                    complete = place
        found += partial is not None
        whole += complete is not None
        other += sum(not result.path.startswith("src/") for result in results)
        print(f"{question['russian']}\n  expected: {question['path']} {targets}")
        print(f"  a part at place {partial}, the whole function at place {complete}")
        for result in results:
            print(f"    {result.score:.2f} {result.path}:{result.start_line}-{result.end_line}")
    print(f"\nIn the first {TOP}: a part {found} of {len(questions)}, whole {whole}")
    print(f"Places taken by tests and examples: {other} of {TOP * len(questions)}")


if __name__ == "__main__":
    main()
