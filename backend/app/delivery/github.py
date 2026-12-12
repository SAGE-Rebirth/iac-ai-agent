"""Opens a pull request through GitHub's Git data API, so no local checkout is needed."""

import hashlib
from typing import Any
from urllib.parse import quote

import httpx

from app.sources.repo import github_headers, parse_repo_url


class DeliveryError(Exception):
    """The pull request couldn't be opened. The message is written for the user."""


# GitHub stops listing changed files here, so a longer list can't be checked.
_COMPARE_LIMIT = 300


def blob_sha(content: str) -> str:
    """The id git gives a file with this content."""
    data = content.encode()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def open_pull_request(
    repo_url: str, token: str, branch: str, title: str, body: str, files: dict[str, str],
    client: httpx.Client | None = None,
) -> str:  # fmt: skip
    owner, repo = parse_repo_url(repo_url)
    base = f"https://api.github.com/repos/{owner}/{repo}"
    with client or httpx.Client(timeout=20) as http:

        def call(method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
            try:
                response = http.request(method, base + path, json=payload, headers=github_headers(token))
            except httpx.HTTPError as exc:
                raise DeliveryError("Couldn't reach GitHub.") from exc
            if response.status_code in (401, 403, 404):
                raise DeliveryError(
                    "GitHub refused access. The token needs read and write access to contents, pull "
                    "requests and workflows on this repository."
                )
            if response.status_code == 422 and path == "/git/refs" and "already exists" in response.text:
                return None
            if response.status_code == 422 and path == "/pulls":
                raise DeliveryError(
                    f"GitHub wouldn't open a pull request from {branch}. It may already have been merged; "
                    "if not, delete that branch and try again."
                )
            if response.status_code >= 400:
                raise DeliveryError(f"GitHub returned status {response.status_code}. Try again shortly.")
            return response.json()

        default = call("GET", "")["default_branch"]
        head = call("GET", f"/git/ref/heads/{default}")["object"]["sha"]
        tree = call("POST", "/git/trees", {
            "base_tree": call("GET", f"/git/commits/{head}")["tree"]["sha"],
            "tree": [{"path": p, "mode": "100644", "type": "blob", "content": c} for p, c in files.items()],
        })  # fmt: skip
        commit = call("POST", "/git/commits", {"message": title, "tree": tree["sha"], "parents": [head]})
        created = call("POST", "/git/refs", {"ref": f"refs/heads/{branch}", "sha": commit["sha"]})
        if created is None:
            # An earlier attempt, or someone else, already made the branch. It's never overwritten, and it's
            # only used if it changes exactly our files to exactly our content: the pull request carries the
            # validation report, which must not vouch for code the validators never saw.
            listed = call("GET", f"/compare/{quote(default, safe='/')}...{quote(branch, safe='/')}").get("files") or []
            # Renames and deletions touch paths outside our files, so only additions and edits can match.
            changed = {f["filename"]: f.get("sha") for f in listed if f.get("status") in ("added", "modified")}
            if (
                len(changed) != len(listed)
                or len(listed) >= _COMPARE_LIMIT
                or changed != {p: blob_sha(c) for p, c in files.items()}
            ):
                raise DeliveryError(
                    f"The branch {branch} already exists with different files. Delete it and try again."
                )
            if pulls := call("GET", f"/pulls?state=open&head={owner}:{quote(branch, safe='/')}"):
                return str(pulls[0]["html_url"])
        pull = call("POST", "/pulls", {"title": title, "body": body, "head": branch, "base": default})
        return str(pull["html_url"])
