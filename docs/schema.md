# Database schema

> **Status:** `archaeologist sync` fills the tables with the history. `archaeologist index` fills the `embedding` columns. `archaeologist ask` fills `saved_replies`.

The schema stores git history and GitHub discussions so that a changed file can be traced to its commit, then to the pull request or issue, and then to the comments that explain the change.

```mermaid
erDiagram
    repositories ||--o{ commits : has
    repositories ||--o{ pull_requests : has
    repositories ||--o{ issues : has
    repositories ||--o{ comments : has
    repositories ||--o{ links : has
    repositories ||--o{ code_chunks : has
    commits |o..o{ links : "by hash"
    pull_requests |o..o{ links : "by number"
    issues |o..o{ links : "by number"
    commits ||--o{ files_changed : changes
    pull_requests |o..o{ comments : "by number"
    issues |o..o{ comments : "by number"

    repositories {
        bigint id PK
        text name UK
        timestamptz github_synced_at
        timestamptz github_full_sync_at
    }
    commits {
        bigint repo_id PK, FK
        text sha PK
        text author
        timestamptz authored_at
        timestamptz committed_at
        text message
        vector embedding
        text embedding_hash
        text embedding_model
        tsvector words
    }
    files_changed {
        bigint repo_id PK, FK
        text commit_sha PK, FK
        text path PK
        integer added
        integer deleted
        text diff
    }
    pull_requests {
        bigint repo_id PK, FK
        integer number PK
        text title
        text body
        text author
        text state
        timestamptz created_at
        timestamptz merged_at
        vector embedding
        text embedding_hash
        text embedding_model
        tsvector words
    }
    issues {
        bigint repo_id PK, FK
        integer number PK
        text title
        text body
        text author
        text state
        timestamptz created_at
        timestamptz closed_at
    }
    comments {
        text kind PK
        bigint id PK
        bigint repo_id FK
        integer number
        text author
        text body
        timestamptz created_at
    }
    links {
        bigint repo_id PK, FK
        text source_kind PK
        text source_id PK
        text kind PK
        integer target_number PK
    }
    code_chunks {
        bigint id PK
        bigint repo_id FK, UK
        text path UK
        text signature
        integer start_line UK
        integer end_line
        text content
        vector embedding
        text embedding_hash
        text embedding_model
        tsvector words
    }
```

`PK` is a primary key, `FK` is a foreign key, `UK` is a unique value. Several `PK` columns in one table form one composite key. Dotted lines are relations that the database does not enforce.

## Tables

| Table | One row is | Primary key | Foreign key |
|---|---|---|---|
| `repositories` | a repository, such as `pallets/flask` | `id` | none |
| `commits` | a commit | `repo_id`, `sha` | `repo_id` → `repositories` |
| `files_changed` | a file changed by a commit | `repo_id`, `commit_sha`, `path` | `repo_id`, `commit_sha` → `commits` |
| `pull_requests` | a pull request | `repo_id`, `number` | `repo_id` → `repositories` |
| `issues` | an issue | `repo_id`, `number` | `repo_id` → `repositories` |
| `comments` | a comment or a review | `kind`, `id` | `repo_id` → `repositories` |
| `links` | a link to a pull request or an issue | all columns | `repo_id` → `repositories` |
| `code_chunks` | a function, a method or the code between them | `id` | `repo_id` → `repositories` |

## Notes

- **Keys come from the data.** A commit, a file in a commit, a pull request or an issue has the same key on every load, so the database rejects duplicates.
- **`repo_id` is part of the keys** because every repository has its own pull request and issue numbers.
- **`comments.number` points to a pull request or an issue.** They share one numbering within a repository, so the number is unambiguous. A foreign key cannot point to two tables, so the loader checks that the target exists. GitHub leaves some items out of its list, for example those of deleted accounts. If a comment refers to such an item, the loader requests it by number.
- **`comments.kind` is part of the key.** GitHub returns discussion comments, comments on code lines and reviews from different endpoints, and their ids are not guaranteed to differ from each other. The values are `discussion`, `code` and `review`.
- **`authored_at` is when the change was written, `committed_at` is when the commit was created in its current form.** They differ after a rebase, for example.
- **Commits are skipped, GitHub data is updated.** A commit never changes, but an issue can be closed and a comment can be edited.
- **Reviews without text are not stored:** an approval without words explains nothing.
- **`github_synced_at` is the start of the last successful run**, so changes made during the run get into the next one. `github_full_sync_at` is the same for the last full run, which also deletes what GitHub no longer has.
- **Merge commits have no files**, because their changes are already in the commits they join.
- **A renamed file is two rows:** the old path is deleted and the new one is added.
- **`embedding` is a list of 1024 numbers that represents the meaning of the text.** It needs the pgvector extension. The size must match the embedding model, and only vectors made by the same model can be compared: the database checks the size but cannot check the model. It is empty until `archaeologist index` calculates it.
- **`embedding_hash` and `embedding_model` tell what the embedding was made from:** the SHA-256 hash of the text and the name of the model. An embedding is calculated again only when one of them changes. The text is the message of a commit, or the title and description of a pull request, up to 8000 characters.
- **`words` is the text prepared for the search by words.** The database fills it with the function `search_words`: common words are dropped, endings are cut off, and names with an underscore are kept whole next to their parts. It changes together with the text.
- **`code_chunks` holds only the current code**, from the last commit of the local copy. `repo_id`, `path` and `start_line` are unique together. `signature` is the name with the parameters, such as `Flask.url_for(self, ...)`, or a class with its parents for the code between its methods. It is empty for the code outside functions and classes. A function that only moved to other lines keeps its embedding. When its text changes, the embedding is removed until the next `archaeologist index`. The embedding is made from the path, the signature and the text.
- **Empty values.** `added`, `deleted` and `diff` are empty for binary files, `merged_at` for pull requests that were not merged, `closed_at` for open issues, `body` when there is no text, and `author` in GitHub data when the account was deleted.

## Saved replies

`saved_replies` has no relations to the other tables. It keeps what the model replied to `archaeologist ask`:

| Column | Meaning |
|---|---|
| `request_hash` | primary key, the SHA-256 hash of everything the model got: its name, the rules, the question with the records, and the format of the reply |
| `reply` | the text of the model |
| `created_at` | when it was written |

- **Nothing has to be deleted when the history changes.** The records are a part of the request, so a changed record gives another hash and the old row is not found.
- **Old rows stay.** They are never shown, they only take space.

## Links

`links` connects commits and pull requests to other pull requests and issues. One row is one link from a source to a number:

| Column | Values |
|---|---|
| `source_kind` | `commit` or `pull_request` |
| `source_id` | the hash of the commit or the number of the pull request |
| `kind` | `mentions`, `closes` or `part_of` |
| `target_number` | the number of a pull request or an issue |

- **`mentions` and `closes` come from texts:** commit messages, titles and descriptions of pull requests. `closes` means that the number follows a word such as `fixes` or `closes`. These links are rebuilt on every run, so a link disappears when the text was edited.
- **`part_of` comes from GitHub:** the commit belongs to the pull request, even if its message has no number. The commit itself can be missing from `commits`: it was squashed, or the local copy of the repository is behind GitHub.
- **References to other repositories are ignored**, and so are numbers that do not exist in this one. A color such as `#333` can still be taken for an issue with the same number.
- **Merges made inside a fork are ignored.** The text "Merge pull request #1 from pallets/master" in a pull request is about number 1 of the fork.
- **The database does not check sources and targets**, because they can be in different tables. The loader saves only links to known pull requests and issues.

## The graph

The same tables can be read as a graph: records are nodes, relations between them are edges. It needs no tables of its own.

| Node | Identified by | Stored in |
|---|---|---|
| commit | hash | `commits` |
| pull request | number | `pull_requests` |
| issue | number | `issues` |
| file | path | `files_changed` |
| author | name | `commits.author` |

| Edge | From | To | Stored in |
|---|---|---|---|
| changes | commit | file | `files_changed` |
| part of | commit | pull request | `links`, `part_of` |
| closes | commit or pull request | pull request or issue | `links`, `closes` |
| mentions | commit or pull request | pull request or issue | `links`, `mentions` |
| wrote | author | commit | `commits.author` |

- **An edge is stored in one direction but can be read in both.** Pull request 5898 closes issue 5895, so from the issue the same row answers which pull request closed it.
- **An edge exists only if somebody left a trace.** When a pull request fixes an issue but neither its text nor its commits have the number, the graph has no path between them.
- **Descriptions of issues and comments are not searched for links**, so a reference that is only there is not an edge.
- **Some nodes are connected to almost everything.** In Flask one author wrote 1865 commits, and `flask/app.py` was changed by 355. Two records that meet only in such a node are usually unrelated.
- **A renamed file is two nodes**, one for each path.
