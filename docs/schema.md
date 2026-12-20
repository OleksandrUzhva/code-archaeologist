# Database schema

> **Status:** `archaeologist sync` fills all the tables.

The schema stores git history and GitHub discussions so that a changed file can be traced to its commit, then to the pull request or issue, and then to the comments that explain the change.

```mermaid
erDiagram
    repositories ||--o{ commits : has
    repositories ||--o{ pull_requests : has
    repositories ||--o{ issues : has
    repositories ||--o{ comments : has
    commits ||--o{ files_changed : changes
    pull_requests |o..o{ comments : "by number"
    issues |o..o{ comments : "by number"

    repositories {
        bigint id PK
        text name UK
    }
    commits {
        bigint repo_id PK, FK
        text sha PK
        text author
        timestamptz authored_at
        timestamptz committed_at
        text message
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

## Notes

- **Keys come from the data.** A commit, a file in a commit, a pull request or an issue has the same key on every load, so the database rejects duplicates.
- **`repo_id` is part of the keys** because every repository has its own pull request and issue numbers.
- **`comments.number` points to a pull request or an issue.** They share one numbering within a repository, so the number is unambiguous. A foreign key cannot point to two tables, so the loader checks that the target exists. GitHub leaves some items out of its list, for example those of deleted accounts. If a comment refers to such an item, the loader requests it by number.
- **`comments.kind` is part of the key.** GitHub returns discussion comments, comments on code lines and reviews from different endpoints, and their ids are not guaranteed to differ from each other. The values are `discussion`, `code` and `review`.
- **`authored_at` is when the change was written, `committed_at` is when the commit was created in its current form.** They differ after a rebase, for example.
- **Commits are skipped, GitHub data is updated.** A commit never changes, but an issue can be closed and a comment can be edited.
- **Reviews without text are not stored:** an approval without words explains nothing.
- **Merge commits have no files**, because their changes are already in the commits they join.
- **A renamed file is two rows:** the old path is deleted and the new one is added.
- **Empty values.** `added`, `deleted` and `diff` are empty for binary files, `merged_at` for pull requests that were not merged, `closed_at` for open issues, `body` when there is no text, and `author` in GitHub data when the account was deleted.

## Planned

A `links` table will connect commits, pull requests and issues through references such as `#123` and `fixes #45`.
