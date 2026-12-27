"""Check whether the links help the agent when the titles of the linked records are not alike.

Usage: uv run --env-file .env python benchmarks/link_quality.py path/to/flask

The questions are chosen by a rule and not by a person: closed issues that exactly one merged pull
request closes. Hard ones share no words in the titles, and nobody names the pull request in the
issue. The program grades the answers: the number of the pull request or its commit must be there.
"""

import json
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor

from answer_quality import FOLDER
from chain_quality import WAYS, WORKERS, add_way
from common import REPO

from archaeologist import agent, db
from archaeologist.run_log import RunLog

COUNTS = {"hard": 10, "easy": 5}
QUESTION = "Каким изменением исправили issue {}?"

# md5 of the number gives an order that is random, but the same every time.
CHOOSE = """
    WITH fixes AS (
        SELECT i.repo_id, i.number AS issue, min(p.number) AS pull, min(i.title) AS issue_title,
               min(p.title) AS pull_title, min(i.body) AS body
        FROM links l
        JOIN repositories r ON r.id = l.repo_id
        JOIN issues i ON i.repo_id = l.repo_id AND i.number = l.target_number
        JOIN pull_requests p ON p.repo_id = l.repo_id AND p.number::text = l.source_id
        WHERE r.name = %(repo)s AND l.source_kind = 'pull_request' AND l.kind = 'closes'
          AND p.merged_at IS NOT NULL AND i.state = 'closed'
        GROUP BY i.repo_id, i.number HAVING count(*) = 1
    ),
    compared AS (
        SELECT *,
               tsvector_to_array(search_words(issue_title))
               && tsvector_to_array(search_words(pull_title)) AS alike,
               strpos(coalesce(body, ''), pull::text) > 0 OR EXISTS (
                   SELECT FROM comments c WHERE c.repo_id = fixes.repo_id
                     AND c.number = fixes.issue AND strpos(c.body, pull::text) > 0
               ) AS named
        FROM fixes
    )
    SELECT issue, pull, issue_title, pull_title, count(*) OVER () FROM compared
    WHERE alike = %(alike)s AND NOT named ORDER BY md5(issue::text) LIMIT %(count)s
"""
FIND_COMMITS = """
    SELECT DISTINCT left(c.sha, 7) FROM commits c JOIN repositories r ON r.id = c.repo_id
    LEFT JOIN links l ON l.repo_id = c.repo_id AND l.source_kind = 'commit' AND l.source_id = c.sha
        AND l.kind = 'part_of' AND l.target_number = %(pull)s
    WHERE r.name = %(repo)s
      AND (l.kind IS NOT NULL OR strpos(split_part(c.message, E'\\n', 1), %(name)s) > 0)
"""


def choose(kind: str) -> list[dict]:
    values = {"repo": REPO, "alike": kind == "easy", "count": COUNTS[kind]}
    questions = []
    with db.connect() as conn:
        rows = conn.execute(CHOOSE, values).fetchall()
        for issue, pull, issue_title, pull_title, _ in rows:
            names = {"repo": REPO, "pull": pull, "name": f"#{pull}"}
            commits = [sha for (sha,) in conn.execute(FIND_COMMITS, names)]
            questions.append(
                {"kind": kind, "issue": issue, "pull": pull, "commits": commits}
                | {"titles": f"{issue_title} | {pull_title}"}
            )
    print(f"{kind}: {len(questions)} of {rows[0][-1]} issues that match the rule")
    return questions


def ask(question: dict, path: str, name: str) -> dict:
    log = RunLog(FOLDER / "agent_logs" / f"link-{question['issue']}-{name}.jsonl")
    log.path.parent.mkdir(parents=True, exist_ok=True)
    log.path.unlink(missing_ok=True)
    text = QUESTION.format(question["issue"])
    found = agent.investigate(text, path, name, log)
    events = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
    right = re.search(rf"\b{question['pull']}\b", found.answer) is not None
    return question | {
        "way": name.split("-")[0],
        "answer": found.answer,
        "right": right or any(sha in found.answer for sha in question["commits"]),
        "complete": found.complete,
        "steps": [f"{e['name']} {e['arguments']}" for e in events if e["event"] == "tool"],
        "requests": sum(event["event"] == "model" for event in events),
        "input_tokens": found.input_tokens,
        "seconds": agent.MODELS[name].seconds[text],
    }


if __name__ == "__main__":
    questions = [question for kind in COUNTS for question in choose(kind)]
    names = [add_way(way, 1) for way in WAYS]
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(ask, q, sys.argv[1], name) for q in questions for name in names]
        results = [job.result() for job in jobs]
    for one in results:
        if one["way"] == WAYS[0]:
            print(f"\n[{one['kind']}] issue {one['issue']} -> PR {one['pull']}: {one['titles']}")
        print(
            f"   {one['way']:8} {'right' if one['right'] else 'WRONG'}"
            f"  requests {one['requests']}  {' -> '.join(one['steps'])}"
        )
    for kind in COUNTS:
        print(f"\n{kind}")
        for way in WAYS:
            chosen = [one for one in results if one["kind"] == kind and one["way"] == way]
            print(f"  {way:8} right {sum(one['right'] for one in chosen)} of {len(chosen)}", end="")
            for key in ("requests", "input_tokens", "seconds"):
                print(f", {key} {statistics.mean(one[key] for one in chosen):.1f}", end="")
            print(f", stopped by a limit {sum(not one['complete'] for one in chosen)}")
    file = FOLDER / "link_quality.json"
    file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAll the answers: {file}")
