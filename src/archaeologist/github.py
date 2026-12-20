"""Read pull requests, issues and discussions from the GitHub API."""

import time
from collections.abc import Iterator
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx2
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

API_URL = "https://api.github.com"
API_VERSION = "2026-03-10"
PAGE_SIZE = 100  # the most that GitHub allows

# One request returns the details of a hundred pull requests.
# REST would need a separate request for every pull request.
PULLS_QUERY = """
query($owner: String!, $name: String!, $after: String, $order: IssueOrder!) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: 100, after: $after, orderBy: $order) {
      pageInfo { hasNextPage endCursor }
      nodes { number updatedAt DETAILS }
    }
  }
}
"""
REVIEWS = """
reviews(first: 50) {
  pageInfo { hasNextPage }
  nodes { fullDatabaseId author { login } body submittedAt }
}
"""
COMMITS = "commits(first: 50) { pageInfo { hasNextPage } nodes { commit { oid } } }"


class RateLimitError(Exception):
    """GitHub does not accept more requests for now."""


def create_client(token: str) -> httpx2.Client:
    """Prepare the connection settings that all requests share."""
    return httpx2.Client(
        base_url=API_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": API_VERSION,
        },
        timeout=60,  # a page of old comments can take more than the default 5 seconds
        follow_redirects=True,  # GitHub redirects when a repository was renamed
    )


def is_temporary(error: BaseException) -> bool:
    """Tell whether the same request may succeed if it is sent again a bit later."""
    if isinstance(error, httpx2.HTTPStatusError):
        return error.response.status_code >= 500
    return isinstance(error, httpx2.TransportError)


@retry(
    retry=retry_if_exception(is_temporary),
    wait=wait_exponential(multiplier=2),  # 2 seconds, then 4
    stop=stop_after_attempt(3),
    reraise=True,
)
def send(
    client: httpx2.Client,
    method: str,
    url: str,
    params: dict | None = None,
    body: dict | None = None,
) -> httpx2.Response:
    """Send one request, repeat it after a temporary failure, stop at the rate limit."""
    response = client.request(method, url, params=params, json=body)
    check_rate_limit(response)
    response.raise_for_status()
    return response


def check_rate_limit(response: httpx2.Response) -> None:
    """Raise RateLimitError if GitHub refused the request because there were too many."""
    if response.status_code not in (403, 429):
        return
    headers = response.headers
    if "retry-after" in headers:
        raise_rate_limit(time.time() + int(headers["retry-after"]))
    if headers.get("x-ratelimit-remaining") == "0":
        raise_rate_limit(int(headers["x-ratelimit-reset"]))
    if response.status_code == 429 or "rate limit" in response.text.lower():
        raise_rate_limit(time.time() + 60)  # GitHub asks to wait at least a minute
    # Otherwise the reason is different, for example no access.


def raise_rate_limit(ready_at: float) -> None:
    local_time = datetime.fromtimestamp(ready_at).astimezone()
    raise RateLimitError(f"GitHub accepts requests again at {local_time:%H:%M:%S %Z}")


def get_server_time(client: httpx2.Client) -> datetime:
    """Return the time on the GitHub side: the clock of this computer can be wrong."""
    # This address does not count towards the request limit.
    return parsedate_to_datetime(send(client, "GET", "/rate_limit").headers["date"])


def changed_after(since: datetime | None) -> dict[str, str]:
    """Build the parameter that limits a list to the items changed at this time or later."""
    return {"since": f"{since.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}"} if since else {}


def read_pages(client: httpx2.Client, path: str, **params: str) -> Iterator[list[dict]]:
    """Yield the pages of a list one by one, following the links to the next page."""
    response = send(client, "GET", path, params={"per_page": PAGE_SIZE, **params})
    yield response.json()
    while "next" in response.links:
        # The link already contains all the parameters.
        response = send(client, "GET", response.links["next"]["url"])
        yield response.json()


def read_issues(
    client: httpx2.Client, name: str, since: datetime | None = None
) -> Iterator[list[dict]]:
    """Yield issues together with pull requests: for GitHub a pull request is also an issue."""
    # The oldest go first, so items created during the download do not shift the pages.
    return read_pages(
        client,
        f"/repos/{name}/issues",
        state="all",
        sort="created",
        direction="asc",
        **changed_after(since),
    )


def read_issue(client: httpx2.Client, name: str, number: int) -> dict | None:
    """Return one issue or pull request, or None if this repository no longer has it."""
    try:
        issue = send(client, "GET", f"/repos/{name}/issues/{number}").json()
    except httpx2.HTTPStatusError as error:
        if error.response.status_code in (404, 410):  # unknown or deleted
            return None
        raise
    # An issue moved to another repository redirects there and has a different number.
    moved = not issue["repository_url"].lower().endswith(f"/{name.lower()}")
    return None if moved else issue


def read_comments(
    client: httpx2.Client, name: str, kind: str, since: datetime | None = None
) -> Iterator[list[dict]]:
    """Yield comments of the whole repository: from discussions or on lines of code."""
    section = {"discussion": "issues", "code": "pulls"}[kind]
    return read_pages(
        client,
        f"/repos/{name}/{section}/comments",
        sort="created",
        direction="asc",
        **changed_after(since),
    )


def read_pulls(
    client: httpx2.Client, name: str, details: str, since: datetime | None
) -> Iterator[list[dict]]:
    """Yield pages of pull requests with the requested details."""
    # GraphQL has no since parameter here. Start with the latest changes and stop at an old one.
    order = (
        {"field": "UPDATED_AT", "direction": "DESC"}
        if since
        else {"field": "CREATED_AT", "direction": "ASC"}
    )
    owner, repository = name.split("/")
    query = PULLS_QUERY.replace("DETAILS", details)
    after = None
    while True:
        variables = {"owner": owner, "name": repository, "after": after, "order": order}
        pulls = send_query(client, query, variables)["repository"]["pullRequests"]
        changed = [
            pull
            for pull in pulls["nodes"]
            if since is None or datetime.fromisoformat(pull["updatedAt"]) >= since
        ]
        yield changed
        if len(changed) < len(pulls["nodes"]) or not pulls["pageInfo"]["hasNextPage"]:
            return
        after = pulls["pageInfo"]["endCursor"]


def read_reviews(
    client: httpx2.Client, name: str, since: datetime | None = None
) -> Iterator[list[dict]]:
    """Yield reviews in the same form as comments from REST, with the number added."""
    for pulls in read_pulls(client, name, REVIEWS, since):
        page = []
        for pull in pulls:
            number, reviews = pull["number"], pull["reviews"]
            if reviews["pageInfo"]["hasNextPage"]:
                # More than 50 reviews are rare, so a separate request for them is fine.
                items = read_all(client, f"/repos/{name}/pulls/{number}/reviews")
                page += [{**review, "number": number} for review in items]
                continue
            page += [
                {
                    "id": int(review["fullDatabaseId"]),
                    "number": number,
                    "user": review["author"],
                    "body": review["body"],
                    "submitted_at": review["submittedAt"],
                }
                for review in reviews["nodes"]
            ]
        yield page


def read_pull_commits(
    client: httpx2.Client, name: str, since: datetime | None = None
) -> Iterator[list[dict]]:
    """Yield the hashes of commits with the number of their pull request."""
    for pulls in read_pulls(client, name, COMMITS, since):
        page = []
        for pull in pulls:
            number, commits = pull["number"], pull["commits"]
            if commits["pageInfo"]["hasNextPage"]:
                items = read_all(client, f"/repos/{name}/pulls/{number}/commits")
                shas = [item["sha"] for item in items]
            else:
                shas = [node["commit"]["oid"] for node in commits["nodes"]]
            page += [{"sha": sha, "number": number} for sha in shas]
        yield page


def read_all(client: httpx2.Client, path: str) -> list[dict]:
    """Return the items of all pages as one list."""
    return [item for page in read_pages(client, path) for item in page]


def send_query(client: httpx2.Client, query: str, variables: dict) -> dict:
    """Send a GraphQL query. Unlike REST, it reports errors with status 200."""
    response = send(client, "POST", "/graphql", body={"query": query, "variables": variables})
    answer = response.json()
    if errors := answer.get("errors"):
        if any(error.get("type") == "RATE_LIMITED" for error in errors):
            raise_rate_limit(int(response.headers.get("x-ratelimit-reset", time.time() + 60)))
        raise RuntimeError(f"GitHub rejected the query: {errors[0]['message']}")
    return answer["data"]
