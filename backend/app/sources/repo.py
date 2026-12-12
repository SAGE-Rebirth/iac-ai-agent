"""Reads a GitHub repository without cloning it.

The tarball is streamed into memory under hard limits. No git process runs, nothing is written to
disk, and links are skipped, so hooks, submodules and path tricks have nothing to act on.
"""

import io
import re
import tarfile
import time
from dataclasses import dataclass

import httpx
from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from app.security import redact

REPO_URL = re.compile(r"https://github\.com/([A-Za-z0-9-]{1,39})/([A-Za-z0-9._-]{1,100}?)(?:\.git)?/?")
MAX_ARCHIVE = 50_000_000
MAX_UNPACKED = 200_000_000
MAX_FILE = 64_000
MAX_KEPT = 4_000_000
MAX_FILES = 5_000
MAX_SECONDS = 60
SKIP_DIRS = {"node_modules", "vendor", ".git", "dist", "build", ".venv", "venv", "target", "__pycache__"}
# Files that exist to hold credentials. Their contents are also redacted, for copies under other names.
SKIP_NAMES = re.compile(
    r"^\.env(?!\.(example|sample|template)$)|\.(pem|key|p12|pfx|jks|keystore|kdbx|tfstate|tfstate\.backup)$"
    r"|^id_[a-z0-9]+$|^[._]netrc$|^\.git-credentials$|^\.pgpass$|^\.dockercfg$|^kubeconfig|^credentials$",
    re.I,
)
# Credential files whose names are only telling inside a particular folder.
SKIP_PATHS = re.compile(r"(?:^|/)(?:\.docker/config\.json|\.kube/config|\.aws/config)$")


class SourceError(Exception):
    """The source can't be read. The message is written for the user."""


@dataclass
class Snapshot:
    name: str
    files: dict[str, str]
    listing: list[str]
    truncated: bool


def parse_repo_url(url: str) -> tuple[str, str]:
    match = REPO_URL.fullmatch(url.strip())
    if not match or match[2] in (".", ".."):
        raise SourceError("Use a GitHub URL such as https://github.com/owner/repo")
    return match[1], match[2]


def github_headers(token: str | None) -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    return headers | ({"Authorization": f"Bearer {token}"} if token else {})


def _download(url: str, token: str | None, client: httpx.Client) -> bytes:
    deadline = time.monotonic() + MAX_SECONDS
    body = bytearray()
    with client.stream("GET", url, headers=github_headers(token), follow_redirects=True) as response:
        if response.status_code in (401, 403, 404):
            raise SourceError("GitHub can't find that repository. If it's private, add a GitHub connection.")
        if response.status_code >= 400:
            raise SourceError(f"GitHub returned status {response.status_code}. Try again shortly.")
        for chunk in response.iter_bytes():
            body += chunk
            if len(body) > MAX_ARCHIVE:
                raise SourceError("That repository is too large. The limit is 50 MB compressed.")
            if time.monotonic() > deadline:
                raise SourceError("Downloading the repository took over 60 seconds.")
    return bytes(body)


def unpack(name: str, archive: bytes) -> Snapshot:
    files: dict[str, str] = {}
    listing: list[str] = []
    kept = seen = 0
    truncated = False
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r|gz") as tar:
            for member in tar:
                seen += max(member.size, 0)
                if seen > MAX_UNPACKED or len(listing) >= MAX_FILES:
                    truncated = True
                    break
                parts = member.name.split("/")[1:]  # drop GitHub's owner-repo-sha folder
                if not member.isreg() or not parts or ".." in parts or SKIP_DIRS & set(parts[:-1]):
                    continue
                path = "/".join(parts)
                listing.append(path)
                if member.size > MAX_FILE or SKIP_NAMES.search(parts[-1]) or SKIP_PATHS.search(path):
                    continue
                if kept + member.size > MAX_KEPT:
                    truncated = True
                    continue
                handle = tar.extractfile(member)
                data = handle.read() if handle else b""
                if b"\0" in data:
                    continue
                files[path] = redact(data.decode("utf-8", errors="replace"))
                kept += member.size
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise SourceError("GitHub sent an archive that couldn't be read.") from exc
    if not listing:
        raise SourceError("That repository has no files.")
    return Snapshot(name, files, sorted(listing), truncated)


def fetch_repo(url: str, token: str | None, client: httpx.Client | None = None) -> Snapshot:
    owner, repo = parse_repo_url(url)
    try:
        with client or httpx.Client(timeout=20) as http:
            archive = _download(f"https://api.github.com/repos/{owner}/{repo}/tarball", token, http)
    except httpx.HTTPError as exc:
        raise SourceError("Couldn't reach GitHub.") from exc
    return unpack(f"{owner}/{repo}", archive)


class _PathArgs(BaseModel):
    path: str = Field(description="Exact path from the file listing")


class _SearchArgs(BaseModel):
    text: str = Field(description="Plain text to find, case-insensitive")


class ReadFile(BaseTool):
    name: str = "read_file"
    description: str = "Read one text file from the repository."
    args_schema: type[BaseModel] = _PathArgs
    _snapshot: Snapshot = PrivateAttr()

    def _run(self, path: str) -> str:
        return self._snapshot.files.get(path, "Not available: missing, binary, too large or sensitive.")[:30_000]


class SearchFiles(BaseTool):
    name: str = "search_files"
    description: str = "Find text across the repository. Returns up to 40 matching lines."
    args_schema: type[BaseModel] = _SearchArgs
    _snapshot: Snapshot = PrivateAttr()

    def _run(self, text: str) -> str:
        needle, hits = text.lower(), []
        for path, content in self._snapshot.files.items():
            for number, line in enumerate(content.splitlines(), 1):
                if needle in line.lower():
                    hits.append(f"{path}:{number}: {line.strip()[:200]}")
                    if len(hits) == 40:
                        return "\n".join(hits)
        return "\n".join(hits) or "No matches."


def repo_tools(snapshot: Snapshot) -> list[BaseTool]:
    read, search = ReadFile(), SearchFiles()
    read._snapshot = search._snapshot = snapshot
    return [read, search]
