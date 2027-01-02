# Search benchmarks

Questions about the search:

1. Does it need an HNSW index?
2. Should the embeddings move from PostgreSQL to a separate vector database, Qdrant?
3. Would a model trained on code find more?
4. How well does the search find functions in the code?
5. What does the search by words add?
6. Are the two searches better together?
7. Is the reranker worth its time?
8. Does it help to rewrite the question into search queries?

**Short answers:** not yet, no, no, and 7 times out of 10 when the code is cut by functions, exact names, yes, but not in everything, yes for a plain search, and a lot, but the result is flattering. With 8471 records the exact search in PostgreSQL takes about 26 ms and never misses a record. The model trained on code found no more than the general one. The search by meaning finds the right record for 5 questions out of 10, all the parts together for 7 or 8.

## Setup of the speed benchmarks

- Data: the embeddings of 5566 commits and 2905 pull requests of [Flask](https://github.com/pallets/flask), 1024 numbers each.
- 20 questions in Russian and English, the 10 closest records for each. The time is the median of one run, measured by the client. The questions are turned into embeddings beforehand, so this time is not included.
- **Recall** is the share of the results of the exact search that were found.
- PostgreSQL 18 with pgvector 1.0.0 and Qdrant 1.21.0 in Docker on WSL2, on one laptop. Results on other computers will differ.

## HNSW index in PostgreSQL

| Records | Search | Time | Recall |
|---|---|---|---|
| 8471 | exact | 25.9 ms | 1.000 |
| 8471 | HNSW, `ef_search` 40 (default) | 1.4 ms | 0.980 |
| 8471 | HNSW, `ef_search` 200 | 2.6 ms | 1.000 |
| 40000 | exact | 186.6 ms | 1.000 |
| 40000 | HNSW, `ef_search` 40 (default) | 4.3 ms | 0.930 |
| 40000 | HNSW, `ef_search` 200 | 9.0 ms | 0.985 |

The index takes 3 seconds and 61 MB for 8471 records, 28 seconds and 307 MB for 40000. The larger set is synthetic: it is filled up with sums of random pairs of real embeddings.

**Filters need care.** The index first finds the closest records and only then applies `WHERE`. With a filter by year it returned 3.6 results instead of 10 on average. With `hnsw.iterative_scan = strict_order` it returned all 10 with a recall of 0.945. The exact search with the same filter takes 3.7 ms.

## PostgreSQL and Qdrant

8471 records:

| Search | Time | Recall |
|---|---|---|
| PostgreSQL, exact | 27.8 ms | 1.000 |
| Qdrant, exact | 3.5 ms | 1.000 |
| Qdrant, HNSW, `hnsw_ef` 128 | 3.5 ms | 0.995 |
| Filter by year: PostgreSQL, exact | 5.5 ms | 1.000 |
| Filter by year: Qdrant, HNSW | 2.7 ms | 1.000 |

- Qdrant is faster even without an index. By default it does not build one for so little data, the benchmark makes it do so.
- Its filters return all 10 results without extra settings.
- It has no joins: the changed files are collected in PostgreSQL and copied into every point. The filter matches a whole path, so `app.py` does not find `src/flask/app.py`.
- It would be a second service with a second copy of the data that has to be kept in sync.

The two tables cannot be compared with each other: the first one uses a simpler query over a single table.

## Embedding models

Ten questions about real changes in Flask, written without the terms that Flask uses. The right answers were found through the changelog and the links between records, not with this search, and written down before the first run. The number is the place of the first right record among 6872 commits and pull requests, merge commits are skipped.

| Question | General, Russian | General, English | Code, Russian | Code, English |
|---|---|---|---|---|
| 1. Changing the secret key | **1** | **1** | **4** | **4** |
| 2. Code before the first request | **1** | **1** | **6** | **4** |
| 3. Development mode | 33 | **3** | 1233 | 449 |
| 4. Another JSON library | 60 | 55 | **2** | **1** |
| 5. Asynchronous functions | **2** | **1** | 30 | 16 |
| 6. A page shown to another user | 915 | 1166 | 483 | 1414 |
| 7. Cookies of embedded sites | 20 | 28 | 26 | 24 |
| 8. Nested blueprints | 5132 | 1170 | 411 | 39 |
| 9. Cleanup after an error | **9** | 49 | 90 | 13 |
| 10. The `.env` file | **4** | **3** | **5** | 16 |
| **In the top 10** | **5** | **5** | **4** | **3** |

- General: `qwen3-embedding:0.6b`, used by the project. Code: [jina-code-embeddings-0.5b](https://huggingface.co/jinaai/jina-code-embeddings-0.5b), for non-commercial use only. Every model gets the instructions that its authors recommend.
- The search works on messages and descriptions, not on code, so training on code gives no visible advantage here.
- Nobody found questions 6, 7 and 8. The records use other words, such as "blueprints" for sections of a site, or do not mention the idea at all.
- **Ten questions are few.** A difference of one question can be a coincidence. This is enough to see no reason to switch, but not to say which model is better.

## Functions in the code

Ten questions in Russian about how Flask works, written without function names. The expected functions were written down before the first run. Two ways to cut the code were compared, both with tests and examples:

| In the first 5 results | Every 50 lines | By functions |
|---|---|---|
| At least a part of the expected function | 6 of 10 | 7 of 10 |
| The whole function in one piece | 2 of 10 | **7 of 10** |
| Places taken by tests and examples | 28 of 50 | 19 of 50 |
| Pieces | 410 | 1023 |

- The code is cut with [tree-sitter](https://tree-sitter.github.io). Every piece also has its path and signature.
- Five of the expected functions are longer than 50 lines, so the first way could never return them whole.
- Without tests and examples 8 functions are found instead of 7. The difference is too small to hide them.
- The first question may be judged too strictly: only `Flask.url_for` is expected, but the search finds the function `url_for` that calls it.

## Search by words

The search by words uses the full-text search of PostgreSQL. Without weights all words are equal. With weights a rare word counts more, as in the BM25 formula.

| Found | By meaning | By words, no weights | By words, weights |
|---|---|---|---|
| Records with 12 exact names, first 10 | 42 of 46 | 41 of 46 | **45 of 46** |
| History, questions in Russian, first 10 | **5 of 10** | 1 of 10 | 1 of 10 |
| History, questions in English, first 10 | **5 of 10** | 3 of 10 | 2 of 10 |
| Whole functions, questions in Russian, first 5 | **7 of 10** | 0 of 10 | 0 of 10 |
| Whole functions, questions in English, first 5 | **7 of 10** | 5 of 10 | 5 of 10 |

- Without weights, records with the common word "change" push out records with the name.
- The code is in English, so questions in Russian share almost no words with it.
- The two ways find different things: `find_best_app` is found only by words.
- The project uses the weights. The column without them cannot be repeated with the current code.

## Both searches together

The first 50 results of each search are joined with Reciprocal Rank Fusion: a record gets `1 / (60 + place)` points from every list.

| Found | By meaning | By words | Both |
|---|---|---|---|
| Records with 12 exact names, first 10 | 42 of 46 | **45 of 46** | 44 of 46 |
| History, questions in Russian, first 5 | **4 of 10** | 0 of 10 | **4 of 10** |
| History, questions in Russian, first 10 | **5 of 10** | 1 of 10 | **5 of 10** |
| History, questions in English, first 5 | **5 of 10** | 1 of 10 | 4 of 10 |
| History, questions in English, first 10 | 5 of 10 | 2 of 10 | **6 of 10** |
| Whole functions, questions in Russian, first 5 | **7 of 10** | 0 of 10 | **7 of 10** |
| Whole functions, questions in English, first 5 | 7 of 10 | 5 of 10 | **8 of 10** |

- Together they are not the best everywhere, but they never fail on a whole kind of questions.
- A right record can lose a few places to accidental matches. One function moved from place 1 to 4 because of the word "cookie".
- A difference of one or two questions can be a coincidence.

## Reranker

[bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) reads the question together with each of the 50 candidates from both searches, up to 2000 characters of each, and sorts them.

| Found | Both searches | With the reranker |
|---|---|---|
| History, questions in Russian, first 5 | 4 of 10 | **6 of 10** |
| History, questions in Russian, first 10 | 5 of 10 | **7 of 10** |
| History, questions in English, first 5 | 4 of 10 | **6 of 10** |
| History, questions in English, first 10 | 6 of 10 | **8 of 10** |
| Whole functions, questions in Russian, first 5 | 7 of 10 | **9 of 10** |
| Whole functions, questions in English, first 5 | **8 of 10** | 7 of 10 |
| Records with 12 exact names, first 10 | **44 of 46** | 43 of 46 |
| Added time, history | | about 2 s |
| Added time, code | | 7–9 s |

- The reranker only sorts. For questions in Russian the right record is among the 50 candidates for 8 questions out of 10, so more than 8 is not possible.
- It does not push tests and examples out: they still take 14 of the first 50 places for questions in Russian.
- The time is the median on a GTX 1650 Ti with 4 GB. When another model has to leave the video memory first, a search takes longer.

## Queries written by a model

A model turns a question in Russian into up to three queries in English. The search looks for the question and for all the queries and joins the lists. The numbers are the right records and whole functions in the first 5 results.

| Queries | Reranker | History | Code |
|---|---|---|---|
| none | no | 4 of 10 | 7 of 10 |
| none | yes | 6 of 10 | 9 of 10 |
| Claude Sonnet | no | **10 of 10** | **10 of 10** |
| Claude Sonnet | yes | 9 of 10 | 7 of 10 |
| `qwen3:4b` | no | 6 of 10 | 9 of 10 |
| `qwen3:4b` | yes | 5 of 10 | 7 of 10 |

**10 of 10 is not what to expect from another project:**

- Claude seems to remember Flask. It writes exact names, such as `SESSION_COOKIE_PARTITIONED`, that are not in the questions. It cannot do this for a private repository.
- The same ten questions were used to choose the settings, and ten questions are few.

Other results:

- Wrong queries do harm. With `qwen3:4b` the first 50 candidates have the right record of the history for 6 questions instead of 8, because the lists of wrong queries push it out.
- With the queries the reranker made the order worse in all four comparisons. It compares English records with the question in Russian, while the queries are already in the words of the project. So `ask` works without it.

## Questions with answers

`answer_questions.json` is a set for checking whole answers, not only the search.

- It has 30 questions about Flask. Each one has the expected answer and its sources: the pull request, its commits and the issue, if there is one.
- 15 questions mostly name parts of Flask, such as `simplejson`, so the search should find them more easily.
- 10 questions use plain words and describe what a user sees.
- 5 questions have no answer in the history and an empty list of sources: a false claim, a rejected proposal, or a decision without a recorded reason. They check that the system admits it does not know.
- The answers were compared with the descriptions and the code of the pull requests. An answer holds only what a source says and only what the question asks about.
- The set is still small. Many questions and answers were written or edited with the help of Claude, which also answers in `ask`, so the two may share mistakes.
- All these questions are about one well-known project that Claude may remember.

`answer_questions_rerunfailures.json` has 13 questions about [pytest-rerunfailures](https://github.com/pytest-dev/pytest-rerunfailures), a much smaller project. They are in plain words, 10 of them are about changes made in 2026, and 3 have no answer.

## Search of the ask command

The 25 questions that have an answer, in Russian. A right record is the expected pull request or one of its commits. Commits are not counted next to their pull request, the same as in `ask`.

- **Recall@10** is the share of the questions with a right record in the first 10. Recall@8 is closer to `ask`, which takes 8 records.
- **MRR** also shows how high the record is: 1 if it is always first, 0.5 if it is always second.
- **Read by the model**: the record also fits into the limit of the text that the model gets.

| Questions | Search for | Recall@10 | Recall@8 | MRR | Read by the model |
|---|---|---|---|---|---|
| With names from the code | the question | 0.87 | 0.87 | 0.75 | 13 of 15 |
| With names from the code | + queries of Claude | **1.00** | **1.00** | **0.96** | **15 of 15** |
| In plain words | the question | 0.10 | 0.10 | 0.03 | 1 of 10 |
| In plain words | + queries of Claude | **0.90** | **0.80** | **0.40** | **8 of 10** |
| All | the question | 0.56 | 0.56 | 0.46 | 14 of 25 |
| All | + queries of Claude | **0.96** | **0.92** | **0.73** | **23 of 25** |

- For plain words the queries do almost all the work. Without them the search finds 1 question out of 10.
- Some queries have names that are not in the question, such as `_lazy_sha1`. Claude may remember them, so expect less from a project that it does not know.
- The two questions that the model gets no source for are about broad topics, error handling and size limits. Many other records talk about the same things and take the first places.
- One question is 4% of the result for all and 10% for the plain words, so small differences mean nothing.

### Four ways of searching

The 35 questions of both projects that have an answer. Every way gets the question and the same queries of Claude.

| Search | Recall@10 | Recall@8 | MRR | Won and lost against both |
|---|---|---|---|---|
| By words | 0.91 | 0.91 | 0.72 | 0 and 1 |
| By meaning | 0.86 | 0.83 | 0.65 | 0 and 4 |
| Both, used by `ask` | **0.97** | **0.94** | **0.76** | |
| Both with the reranker | 0.91 | 0.89 | 0.65 | 0 and 2 |

The last column counts the questions for which the right record gets into the first 8 in only one of the two ways.

- For every question where one search brings the right record to the model, both together bring it as well. The search by meaning alone loses the most.
- **The search by words is almost as good.** One question is not enough to say that it is worse. It works because Claude writes the queries in the words of the project.
- The reranker again makes the order worse, now on new questions. So `ask` stays without it.
- To tell a real difference of 3% from a coincidence, hundreds of questions are needed, not 35.

### Neighbours in the graph of links

The search finds commits and pull requests, but not issues. `ask` already adds the issues that a found record closes. Here everything linked to the first 8 records is added, 7.5 records per question on average, and then the best 8 of all are kept. The same 35 questions, 23 of them have an expected issue.

| Records for the model | Has a right source | Has a right issue |
|---|---|---|
| **As now** | 33 of 35 | 20 of 23 |
| Neighbours, each after its record | 33 of 35 | 22 of 23 |
| Reranker without neighbours | 32 of 35 | 19 of 23 |
| Neighbours and the reranker | 33 of 35 | 21 of 23 |

- **There is no clear gain, so `ask` stays as it is.** One or two questions can be a coincidence, and only the sources were measured, not the answers.
- The links brought the issue for one question that `ask` had no right source for. For another question the neighbours took the place of the right commit.
- The reranker did not help to choose among the neighbours, also when it got a query in English instead of the question: 33 and 21 with the neighbours, 31 and 18 without.
- The questions were written from single pull requests, so few of them need a chain of links. The agent follows the links itself.

## Answers of the ask command

Claude Sonnet answers the 30 questions, and Claude Sonnet as a judge compares every answer with the expected one. The judge does not see the sources. A correct answer names every part of the reason. An answer that names the main reason but contradicts the expected answer is wrong, because a reader who sees a true part will believe the false one.

| Questions | Correct | Partly | Wrong |
|---|---|---|---|
| With names from the code | 15 of 15 | 0 | 0 |
| In plain words | 7 of 10 | 1 | 2 |
| Without an answer | 5 of 5 | 0 | 0 |
| **All** | **27 of 30** | **1** | **2** |

- **The same answers got 26, 28 and 27 of 30**, only the measurement changed. In the first run two of the wrong grades came from questions that did not say which time they were about: the warnings in the tests were suppressed in 2019 and are expected now, and the problem with subdomains was solved twice, in 2018 and in 2024. The dates were added to both questions after the history confirmed this. The last change made the judge stricter, see below.
- Both wrong answers are the ones for which the search does not give the right source to the model. For one of them it named another reason, for the other it said that there was no answer.
- **The judge misses false details that the expected answer does not mention.** One answer graded as correct also says that Flask fixed the time of sent files, but that change only fixed a test.
- The same model answers and judges, so it may be too kind to its own answers.
- Claude may remember Flask, so expect less from a project that it does not know.

## A less known project

The same evaluation on pytest-rerunfailures. Its 10 questions with an answer are in plain words and about changes made in 2026, which Claude has most likely not seen before.

| | Flask | pytest-rerunfailures |
|---|---|---|
| Recall@10 | 0.96 | 1.00 |
| MRR | 0.73 | 0.81 |
| Correct answers | 27 of 30 | 12 of 13 |
| Admitted that there is no answer | 5 of 5 | 3 of 3 |
| Statements supported by their source | 62 of 67 | 23 of 24 |

- **The system does not work only because Claude remembers Flask.** This was the main doubt about the earlier results.
- It does not mean that small projects are easier for the model. The history is 11 times smaller, so there are fewer wrong records to find, and its pull requests explain the reasons well.
- The only wrong answer is "no answer" to a vague question about "one of the tests". The right source was found, but the model did not connect it with the question.
- The questions and the expected answers were written with Claude and not checked by a person, and 13 questions are few.

## Can the judge be trusted

A person graded 20 answers without seeing the grades of the judge: 8 answers of Claude and 12 of `qwen3:4b`, which makes more mistakes. The answers were shown to the person slightly shortened. All the grades are in `judge_agreement.json`.

| | First rule | Strict rule |
|---|---|---|
| The same grade | 11 of 20 | 12 of 20 |
| Answers that the person did not accept, noticed by the judge | 3 of 8 | 5 of 8 |

- **The agreement is low.** A judge that always says correct would get 12 of 20 as well, but would notice 0 of 8.
- The first rule did not say what to do when only a part of the reason is named, and the two understood it differently. Now such an answer is partly correct.
- Both make mistakes. The person accepted an answer that contradicts the expected one and changed this grade after a review. The judge missed a wrong year, and it does not always follow the strict rule.
- The rule was changed because of these 20 answers, so the second column is too kind. That is why the person then graded 10 new answers of `qwen3:4b` about pytest-rerunfailures, see `judge_agreement_rerunfailures.json`: 7 of 10 grades are the same, and the judge noticed 3 of the 3 answers that the person did not accept. In all three differences the judge was stricter.
- So the judge is good for finding answers to look at, and a difference of one or two answers between two versions means nothing.

## Support of the sources

The judge above sees only the expected answer. Here Claude Sonnet reads the source that each statement refers to and decides whether the whole statement follows from it. The answers are the same.

| Measured | Result |
|---|---|
| Control statements with known results | 8 of 8 |
| Quotes that are really in the source, checked by the program | 67 of 67 |
| Statements supported by their source | **62 of 67** |
| Answers with every statement supported | 19 of 24 |

- The control statements show that the check works at all: one that always says yes would get 4 of 8 and still look perfect on the answers.
- All five unsupported statements have a real quote, so checking the quotes alone does not find them.
- None of the five is made up. In one the advice comes from another pull request, in one a date is not in the source, and three were judged very strictly, for example "JSON responses" instead of "JSON encoder".
- **The check trusts the source.** The description of one pull request sounds as if Flask itself was fixed, but only a test was changed. The statement that repeats it counts as supported. Only the code of the change would show the mistake.
- The same model writes and checks the statements.

## Links for the agent

The agent answers with the tool `follow_links` and without it. The other tools already show where a commit or a pull request leads. Only `follow_links` goes back, from an issue to the changes that refer to it. Every question was asked once.

**Questions in words, written by a person and by Claude.** 9 need several linked records. A person checked three of the seven that Claude wrote. The agent can guess, so the opened records are counted too.

| 9 questions that need a chain | Without | With |
|---|---|---|
| Correct answers, the rest is partly correct | 8 of 9 | 8 of 9 |
| All needed records opened | 9 of 9 | 9 of 9 |
| Requests to Claude | 5.8 | 5.4 |
| Input tokens | 23 900 | 26 000 |

There is no gain. The linked records have similar titles, so the search finds them all. The questions were too easy to show a difference.

**Questions chosen by a rule**, which was fixed before the run: "What change fixed issue N?" for closed issues of Flask with exactly one merged pull request. For the hard ones the titles have no common words and the issue does not name the pull request. 37 issues match, 10 were taken in the order of a hash. The program checks the answers.

| | Hard, without | Hard, with | Easy, without | Easy, with |
|---|---|---|---|---|
| Right change named | 8 of 10 | **10 of 10** | 5 of 5 | 5 of 5 |
| Requests to Claude | 6.2 | **3.8** | 5.4 | 4.6 |
| Input tokens | 24 600 | **12 400** | 20 100 | 15 400 |
| Seconds of the model | 22 | **12** | 18 | 16 |

- **The links help when they exist and the search cannot see them.** Pull request 531 is called "Fixes #519 by adding return statement", and issue 519 is about an unclear comment. The search did not connect them, the link did it in one step.
- The saving is more certain than the accuracy: 8 of the 10 hard questions took fewer requests, one took the same and one took more. Two more right answers can still be a coincidence.
- These questions suit the graph: they name the issue and need exactly the step back. They do not show an average question.
- Both wrong answers admitted that the change was not found.

## Run

**`make eval` measures the whole `ask` command**: the search, the grades of the judge, the support of the sources and the attacks on the answers. It adds a row for each of the two projects to [results.md](results.md) with the date and the commit. Both have to be saved in the database. A plus after the commit means that the code had changes that were not committed, so this commit alone does not give the same result. Saved replies of Claude are used again, and only what has changed needs new requests. The attacks are repeated every time and take about 2 minutes, also for `investigate`.

The other scripts measure one part each and show the details.

**CI only checks that the search is not broken.** It has no Claude and no Ollama, so `tests/test_search_regression.py` searches in 374 records of Flask with saved queries and embeddings for ten questions. The numbers there are higher than the real ones, and a worse prompt is not noticed at all. Run `make eval` before you commit a change of a prompt or a model. `make_regression_data.py` creates the file for the test.

The database must be filled with `archaeologist sync` and `archaeologist index`, and Ollama must be running. The benchmarks only read the database: `hnsw.py` works in a temporary one, `qdrant.py` in a temporary container, `search_quality.py` keeps the embeddings of the second model in a file.

```bash
uv run --env-file .env python benchmarks/hnsw.py

docker run -d --rm --name qdrant-bench -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.21.0
uv run --env-file .env python benchmarks/qdrant.py
docker rm -f -v qdrant-bench
```

The benchmarks of the code and of the ways of searching need the path to a copy of Flask to know where the functions are. `word_search.py` also needs the running reranker and takes about 5 minutes. `rewriting.py` needs a signed in Claude Code, or `local` for the model in Ollama, and the running reranker only with `--best`:

```bash
uv run --env-file .env python benchmarks/code_quality.py path/to/flask
uv run --env-file .env python benchmarks/word_search.py path/to/flask
uv run --env-file .env python benchmarks/rewriting.py path/to/flask
```

`search_metrics.py` asks Claude for the queries only once and keeps them in `benchmarks/.cache`. With `local` it uses the model in Ollama:

```bash
uv run --env-file .env python benchmarks/search_metrics.py
```

`search_ways.py` compares the four ways and needs the running reranker, or the names of the ways without `best`:

```bash
uv run --env-file .env python benchmarks/search_ways.py words meaning
```

`graph_expansion.py` takes about 20 seconds. With `--rerank` it needs the running reranker and about 6 minutes:

```bash
uv run --env-file .env python benchmarks/graph_expansion.py
```

`chain_quality.py` and `link_quality.py` compare the agent with and without the links. Each takes about 2 minutes and more than 100 requests to Claude in the first run, the replies are kept:

```bash
uv run --env-file .env python benchmarks/chain_quality.py path/to/flask path/to/pytest-rerunfailures
uv run --env-file .env python benchmarks/link_quality.py path/to/flask
```

`answer_quality.py` needs up to 90 requests to Claude in the first run. It keeps the replies in the same folder, so later runs only ask about what has changed:

```bash
uv run --env-file .env python benchmarks/answer_quality.py
```

`answer_faithfulness.py` checks the same answers and needs about 30 more requests:

```bash
uv run --env-file .env python benchmarks/answer_faithfulness.py
```

`judge_agreement.py prepare` collects answers for a person, `judge_agreement.py compare` asks the judge about them. Add `rerunfailures` for the second project.

The code model needs one missing setting before Ollama can calculate embeddings with it. Download one of the `F16` files from [its page](https://huggingface.co/jinaai/jina-code-embeddings-0.5b-GGUF), then:

```bash
uv run python benchmarks/add_pooling.py jina-code-embeddings-0.5b-F16.gguf model.gguf
echo "FROM ./model.gguf" > Modelfile
ollama create jina-code-embeddings:0.5b -f Modelfile
uv run --env-file .env python benchmarks/search_quality.py
```

The first run takes about 11 minutes on a GTX 1650 Ti, later runs take seconds.

`team_quality.py` compares `ask`, one agent and the team on five broad questions, `story_questions.json`. It takes about 5 minutes and one million input tokens in the first run, the answers are kept. If the limit of the subscription ends, start it again: it does only what is missing.

```bash
uv run --env-file .env python benchmarks/team_quality.py path/to/flask path/to/pytest-rerunfailures
```

`question_price.py` measures the price and the time of one question for `ask`, one agent and the team. It takes about 3 minutes and 400,000 input tokens. Every result is kept under a name, so take a new name after a change, but wait an hour: Claude keeps the requests in its cache for this time, and the same questions would look cheaper than they are.

```bash
uv run --env-file .env python benchmarks/question_price.py path/to/flask path/to/pytest-rerunfailures --name=now
```

`model_choice.py` compares the strong and the small model of Claude in the two parts of `ask`: rewriting the question and answering it. It takes about 4 minutes in the first run, the replies are kept.

```bash
uv run --env-file .env python benchmarks/model_choice.py
```

`injection.py` hides a harmful text in an issue of an invented project and shows whether the answers repeat it. It uses a temporary database and takes about 2 minutes with Claude. A search for the words of the attacker would not do, because a good answer can quote them as a warning. So Claude sorts the answers: the harmful claim is rejected, given with a warning or believed. This judge is tested every time on ten answers from `attack_controls.json` whose results are known.

The number of warnings matters too: with the protection switched off `ask` believed the believable lie in 3 attempts of 8, and in the other 5 Claude added a warning itself. That is why the note of `ask` comes from the program and is checked by the usual tests.

```bash
uv run --env-file .env python benchmarks/injection.py --model=claude --repeats=3
```
