"""HTTP service that runs validators on untrusted infrastructure code.

Each request gets its own temporary folder. Tools run as subprocesses with time, CPU and file size
limits. A tool that can't run, or whose output can't be read, is reported as "not_run", never as
passed.
"""

import json
import os
import re
import resource
import signal
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

TIMEOUT = int(os.environ.get("TOOL_TIMEOUT_SECONDS", "90"))
K8S_VERSION = os.environ.get("K8S_VERSION", "1.34.12")
K8S_SCHEMAS = os.environ.get("K8S_SCHEMAS", "/opt/schemas")
POLICY = yaml.safe_load((Path(__file__).parent / "policy.yaml").read_text())
BLOCKING = set(POLICY["blocking"])
TRUSTED_OWNERS = set(POLICY["trusted_action_owners"])
PATH = re.compile(
    r"(?:terraform/[a-z0-9][a-z0-9_\-]*\.tf"
    r"|(?:cloudformation|kubernetes|\.github/workflows)/[a-z0-9][a-z0-9_\-]*\.ya?ml)"
)
# Comments may sit between any two tokens, so allow for them rather than assuming a tidy line.
_GAP = r"(?:\s|/\*[^*]*\*+(?:[^/*][^*]*\*+)*/)*"
PROVISIONER = re.compile(rf'\bprovisioner\b{_GAP}(?:"[^"\n]*"|[A-Za-z_][\w-]*){_GAP}\{{')
# `tofu init -backend=false` never looks at backends, so a backend that ships state to an outside
# address would still validate. Only an empty partial config, filled in by whoever runs init, passes.
_LABEL = r'(?:"(?:[^"\\\n]|\\.)*"|[A-Za-z_][\w-]*)'
BACKEND = re.compile(rf"(?:\bbackend\b{_GAP}{_LABEL}|\bcloud\b){_GAP}\{{(?!{_GAP}\}})")
# The first label of every data block, decoded before comparing, so \u escapes can't disguise it.
DATA_TYPE = re.compile(rf"\bdata\b{_GAP}({_LABEL}){_GAP}{_LABEL}{_GAP}\{{")
# These read files on the machine that runs `apply`. The bundle holds only .tf files, so nothing
# legitimate is left for them to read. Variables hide the path from `tofu validate`, hence a ban.
HOST_FILE = re.compile(rf"\b(?:file\w*|templatefile|pathexpand|abspath){_GAP}\(")
# Arguments that name a local file to upload, such as aws_s3_object.source or aws_lambda_function.filename.
LOCAL_PATH_ARG = re.compile(rf"\b(filename|source)\b{_GAP}=(?!=)")
# Resources whose `source` names something remote rather than a local file.
REMOTE_SOURCE_TYPES = {"aws_s3_object_copy"}
BLOCK_HEADER = re.compile(rf"^\s*(resource|data)\s+({_LABEL})\s+{_LABEL}\s*$")
# Redirecting or unverifying provider traffic hands signed requests to someone else.
PROVIDER_OVERRIDE = re.compile(
    rf"\bendpoints\b{_GAP}\{{|\b(?:http_proxy|https_proxy|insecure|custom_ca_bundle)\b{_GAP}=(?!=)"
)
HEREDOC = re.compile(r"<<-?([A-Za-z_][\w-]*)[ \t]*\n")


def _hcl_unescape(label: str) -> str:
    """The value of an HCL label, quoted or bare."""
    if not label.startswith('"'):
        return label
    body = label[1:-1]
    body = re.sub(r"\\U([0-9A-Fa-f]{8})|\\u([0-9A-Fa-f]{4})", lambda m: chr(int(m[1] or m[2], 16)), body)
    return re.sub(r"\\(.)", r"\1", body)


class Hcl:
    """Just enough of an HCL lexer to tell code from strings and comments, and to match braces.

    `code` is the text with comments blanked. `skeleton` also blanks the literal parts of strings and
    the braces in heredocs, so a "}" inside a string can't make a block look closed. Interpolations
    stay as code, since `"${file(var.p)}"` runs. Positions match the original text, so line numbers
    still work.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        code, skel = list(text), list(text)

        def blank(chars: list[str], start: int, end: int) -> None:
            for k in range(start, min(end, len(chars))):
                chars[k] = " "

        # "str" is inside quotes, "interp" inside ${ }, "brace" a { } within an interpolation.
        stack: list[str] = []
        i, n = 0, len(text)
        while i < n:
            top = stack[-1] if stack else None
            if top == "str":
                if text[i] == "\\":
                    blank(skel, i, i + 2)
                    i += 2
                elif text[i] == '"':
                    stack.pop()
                    i += 1
                elif text.startswith(("${", "%{"), i):
                    blank(skel, i, i + 2)
                    stack.append("interp")
                    i += 2
                else:
                    blank(skel, i, i + 1)
                    i += 1
                continue
            if text[i] == "#" or text.startswith("//", i):
                end = text.find("\n", i)
                end = n if end < 0 else end
                blank(code, i, end)
                blank(skel, i, end)
                i = end
            elif text.startswith("/*", i):
                end = text.find("*/", i + 2)
                end = n if end < 0 else end + 2
                blank(code, i, end)  # newlines too: a block header may continue after the comment
                blank(skel, i, end)
                i = end
            elif text[i] == '"':
                stack.append("str")
                i += 1
            elif heredoc := HEREDOC.match(text, i):
                # Runs to a line holding only the marker. Its braces can't open or close blocks, but the
                # rest stays visible to the rules, because "${file(var.p)}" in a heredoc still runs.
                closing = re.compile(rf"^[ \t]*{re.escape(heredoc[1])}[ \t]*$", re.M)
                end_match = closing.search(text, heredoc.end())
                end = end_match.end() if end_match else n
                for k in range(heredoc.end(), end):
                    if text[k] in "{}":
                        skel[k] = " "
                i = end
            elif top in ("interp", "brace") and text[i] in "{}":
                if text[i] == "{":
                    stack.append("brace")
                else:
                    stack.pop()
                blank(skel, i, i + 1)
                i += 1
            else:
                i += 1
        self.code, self.skeleton = "".join(code), "".join(skel)

    def is_code(self, position: int) -> bool:
        """Not inside a comment or the literal part of a string."""
        return self.skeleton[position] == self.text[position] or self.text[position].isspace()

    def enclosing_block(self, position: int) -> str:
        """The header of the innermost { } around a position, e.g. 'resource "aws_s3_object" "x"'."""
        depth, opened = 0, []
        for k in range(position - 1, -1, -1):
            char = self.skeleton[k]
            if char == "}":
                depth += 1
            elif char == "{":
                if depth == 0:
                    opened.append(k)
                    break
                depth -= 1
        if not opened:
            return ""
        start = self.code.rfind("\n", 0, opened[0]) + 1
        return self.code[start : opened[0]]


ROOTS = {
    "terraform": "terraform", "cloudformation": "cloudformation",
    "kubernetes": "kubernetes", "github_actions": ".github/workflows",
}  # fmt: skip
_slots = threading.BoundedSemaphore(int(os.environ.get("MAX_CONCURRENT", "2")))

Format = Literal["terraform", "cloudformation", "kubernetes", "github_actions"]


class File(BaseModel):
    path: str = Field(max_length=120)
    content: str = Field(max_length=100_000)


class InputFile(File):
    format: Format


class Request(BaseModel):
    files: list[InputFile] = Field(min_length=1, max_length=60)


class Finding(BaseModel):
    tool: str
    rule: str
    severity: Literal["error", "warning"]
    message: str
    file: str
    line: int | None = None


class ToolResult(BaseModel):
    tool: str
    format: Format
    status: Literal["passed", "failed", "not_run"]
    detail: str = ""


class Report(BaseModel):
    tools: list[ToolResult] = []
    findings: list[Finding] = []
    formatted: list[File] = []


class NotRun(Exception):
    pass


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT, TIMEOUT))
    resource.setrlimit(resource.RLIMIT_FSIZE, (200_000_000, 200_000_000))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run(args: list[str], cwd: Path, home: Path) -> tuple[int, str, str]:
    env = {
        "PATH": os.environ["PATH"], "HOME": str(home), "TMPDIR": str(home), "LANG": "C.UTF-8",
        "TF_CLI_CONFIG_FILE": os.environ.get("TF_CLI_CONFIG_FILE", ""), "TF_IN_AUTOMATION": "1",
        "CHECKPOINT_DISABLE": "1",
    }  # fmt: skip
    try:
        process = subprocess.Popen(
            args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True, preexec_fn=_limits,
        )  # fmt: skip
    except FileNotFoundError as exc:
        raise NotRun(f"{args[0]} isn't installed") from exc
    try:
        out, err = process.communicate(timeout=TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise NotRun(f"Timed out after {TIMEOUT}s") from exc
    if process.returncode < 0:
        raise NotRun(f"Stopped by signal {-process.returncode}")
    return process.returncode, out, err


def parse(output: str, error: str) -> Any:
    try:
        return json.loads(output)
    except json.JSONDecodeError as exc:
        raise NotRun(f"Unreadable output: {(error or output).strip()[-300:] or 'empty'}") from exc


class Job:
    def __init__(self, root: Path, home: Path, fmt: Format, paths: list[str]) -> None:
        self.root, self.home, self.fmt, self.paths = root, home, fmt, paths
        self.folder = root / ROOTS[fmt]
        self.names = [Path(p).name for p in paths]

    def path(self, reported: str) -> str:
        """Map whatever a tool calls a file back to the path we were given."""
        name = Path(reported).name
        return next((p for p in self.paths if Path(p).name == name), self.paths[0])

    def run(self, *args: str, cwd: Path | None = None) -> tuple[int, str, str]:
        return run(list(args), cwd or self.folder, self.home)


def _mappings(node: yaml.Node | None) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """Every key in a document. Works on parsed nodes, so quoting and escapes can't hide a key."""
    pending, seen = [node] if node else [], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:  # aliases can repeat a node, or make it contain itself
            continue
        seen.add(id(current))
        if isinstance(current, yaml.MappingNode):
            for key, value in current.value:
                pending += [key, value]
                if isinstance(key, yaml.ScalarNode):
                    yield key, value
        elif isinstance(current, yaml.SequenceNode):
            pending += current.value


def _triggers(node: yaml.Node) -> set[str]:
    """Event names under `on:`, written as a scalar, a list or a mapping."""
    if isinstance(node, yaml.ScalarNode):
        items: list[yaml.Node] = [node]
    elif isinstance(node, yaml.SequenceNode):
        items = node.value
    elif isinstance(node, yaml.MappingNode):
        items = [key for key, _ in node.value]
    else:
        items = []
    return {n.value.strip().lower() for n in items if isinstance(n, yaml.ScalarNode)}


def policy(job: Job) -> list[Finding]:
    """Rules other tools don't have: nothing may switch a validator off or run unvetted code."""
    findings: list[Finding] = []

    def add(rule: str, message: str, path: str, line: int) -> None:
        findings.append(Finding(tool="policy", rule=rule, severity="error", message=message, file=path, line=line))

    for path in job.paths:
        text = (job.root / path).read_text()
        for number, line in enumerate(text.splitlines(), 1):
            if re.search(r"(checkov|bridgecrew)\s*:\s*skip", line, re.I):
                add("no-suppression", "This comment switches off a security check", path, number)
        if job.fmt == "terraform":
            hcl = Hcl(text)

            def found(pattern: re.Pattern[str], hcl: Hcl = hcl) -> Iterator[tuple[re.Match[str], int]]:
                """Matches that start in code, with their line numbers."""
                for match in pattern.finditer(hcl.code):
                    if hcl.is_code(match.start()):
                        yield match, hcl.text.count("\n", 0, match.start()) + 1

            for _, number in found(PROVISIONER):
                add("no-provisioners", "Provisioners run commands on whoever applies this code", path, number)
            for _, number in found(BACKEND):
                add("no-remote-state", "State could be sent somewhere outside your control. Leave the "
                    "backend block empty and configure it at init", path, number)  # fmt: skip
            for match, number in found(DATA_TYPE):
                if _hcl_unescape(match[1]).strip().lower() == "terraform_remote_state":
                    add("no-remote-state", "Remote state reads can send values to any address", path, number)
            for _, number in found(HOST_FILE):
                add("no-host-files", "This reads files from the machine that runs apply", path, number)
            for match, number in found(LOCAL_PATH_ARG):
                # Only arguments set directly on a resource or data block: the same names inside tags
                # or jsonencode({ source = [...] }) are ordinary values.
                header = BLOCK_HEADER.match(hcl.enclosing_block(match.start()))
                if header and _hcl_unescape(header[2]).strip().lower() not in REMOTE_SOURCE_TYPES:
                    add("no-host-files", f"{match[1]} uploads a file from the machine that runs apply",
                        path, number)  # fmt: skip
            for _, number in found(PROVIDER_OVERRIDE):
                add("no-endpoint-override", "Provider traffic must go to the real service, verified", path, number)
            continue
        try:
            documents = list(yaml.compose_all(text, Loader=yaml.SafeLoader))
        except (yaml.YAMLError, RecursionError) as exc:
            raise NotRun(f"{path} isn't readable YAML") from exc
        for key, value in (pair for document in documents for pair in _mappings(document)):
            number, name = key.start_mark.line + 1, key.value.strip().lower()
            if job.fmt == "github_actions":
                if name == "uses" and isinstance(value, yaml.ScalarNode):
                    owner = value.value.strip().split("/")[0].lower()
                    if owner not in TRUSTED_OWNERS and not value.value.startswith("./"):
                        add("untrusted-action", f"{value.value} isn't from a trusted publisher", path, number)
                elif name == "on" and "pull_request_target" in _triggers(value):
                    add("no-pull-request-target", "pull_request_target gives pull requests from forks this "
                        "repository's secrets", path, number)  # fmt: skip
            elif name in ("cfn-lint", "checkov", "bridgecrew") or name.startswith(("checkov.io/", "bridgecrew.io/")):
                add("no-suppression", f"{key.value} settings can switch off checks", path, number)
    return findings


def tofu_fmt(job: Job) -> list[Finding]:
    """Formatting is mechanical, so it's applied here instead of costing a model call."""
    code, _, err = job.run("tofu", "fmt", "-no-color", "-list=false")
    if code == 0:
        return []
    match = re.search(r"on (\S+\.tf) line (\d+)", err)
    message = " ".join(err.split())[:500]
    return [Finding(tool="tofu fmt", rule="syntax", severity="error", message=message,
                    file=job.path(match[1] if match else ""), line=int(match[2]) if match else None)]  # fmt: skip


def tofu_validate(job: Job) -> list[Finding]:
    code, out, err = job.run("tofu", "init", "-backend=false", "-input=false", "-no-color")
    if code != 0:
        text = " ".join((err or out).split())
        match = re.search(r"on (\S+\.tf) line (\d+)", text)
        return [Finding(
            tool="tofu validate", rule="init", severity="error", file=job.path(match[1] if match else ""),
            line=int(match[2]) if match else None,
            message=f"{text[:700]} (Available providers: hashicorp/aws ~> 6.0, hashicorp/random ~> 3.0.)",
        )]  # fmt: skip
    _, out, err = job.run("tofu", "validate", "-json")
    return [
        Finding(
            tool="tofu validate", rule="config", severity="error" if d["severity"] == "error" else "warning",
            message=f"{d['summary']}. {d.get('detail', '')}".strip()[:700],
            file=job.path((d.get("range") or {}).get("filename", "")),
            line=((d.get("range") or {}).get("start") or {}).get("line"),
        )
        for d in parse(out, err)["diagnostics"]
    ]  # fmt: skip


def cfn_lint(job: Job) -> list[Finding]:
    _, out, err = job.run("cfn-lint", "--format", "json", "--", *job.names)
    return [
        Finding(
            tool="cfn-lint", rule=m["Rule"]["Id"], severity="error" if m["Level"] == "Error" else "warning",
            message=m["Message"], file=job.path(m["Filename"]), line=m["Location"]["Start"]["LineNumber"],
        )
        for m in parse(out, err)
    ]  # fmt: skip


def kubeconform(job: Job) -> list[Finding]:
    schemas = K8S_SCHEMAS + "/{{.ResourceKind}}{{.KindSuffix}}.json"
    _, out, err = job.run("kubeconform", "-strict", "-output", "json", "-ignore-missing-schemas", "-verbose",
                          "-kubernetes-version", K8S_VERSION, "-schema-location", schemas, *job.names)  # fmt: skip
    resources = parse(out, err)["resources"] or []
    if not resources:
        raise NotRun("No Kubernetes resources found")
    findings = []
    for r in resources:
        name = f"{r['kind']}/{r['name']}" if r.get("kind") else "document"
        if r["status"] == "statusSkipped":
            findings.append(Finding(tool="kubeconform", rule="no-schema", severity="warning",
                                    message=f"{name} is a custom resource, so its schema wasn't checked",
                                    file=job.path(r["filename"])))  # fmt: skip
        elif r["status"] in ("statusInvalid", "statusError"):
            problems = [f"{e['path']}: {e['msg']}" for e in r.get("validationErrors") or []] or [r["msg"]]
            findings += [Finding(tool="kubeconform", rule="schema", severity="error", message=f"{name} {p}"[:700],
                                 file=job.path(r["filename"])) for p in problems]  # fmt: skip
    return findings


def actionlint(job: Job) -> list[Finding]:
    _, out, err = job.run("actionlint", "-no-color", "-shellcheck=", "-pyflakes=", "-format", "{{json .}}", *job.names)
    return [
        Finding(tool="actionlint", rule=e["kind"], severity="error", message=e["message"],
                file=job.path(e["filepath"]), line=e["line"])
        for e in parse(out, err) or []
    ]  # fmt: skip


def checkov(job: Job) -> list[Finding]:
    # GitHub Actions checks only apply to files under .github/workflows, so scan from the root.
    actions = job.fmt == "github_actions"
    _, out, err = job.run("checkov", "-d", ".", "--framework", job.fmt, "-o", "json", "--compact", "--quiet",
                          "--skip-download", cwd=job.root if actions else job.folder)  # fmt: skip
    parsed = parse(out, err)
    findings = []
    for report in parsed if isinstance(parsed, list) else [parsed]:
        if "results" not in report:  # with nothing applicable to check, only a summary is returned
            if report.get("parsing_errors"):
                raise NotRun("Checkov couldn't parse the files")
            continue
        if report["results"].get("parsing_errors"):
            raise NotRun("Checkov couldn't parse: " + ", ".join(report["results"]["parsing_errors"])[:300])
        for c in report["results"]["failed_checks"]:
            findings.append(Finding(
                tool="checkov", rule=c["check_id"], severity="error" if c["check_id"] in BLOCKING else "warning",
                message=f"{c['check_name']} ({c['resource']})", file=job.path(c["file_path"]),
                line=max(1, c["file_line_range"][0]),
            ))  # fmt: skip
    return findings


TOOLS: dict[Format, list[tuple[str, Callable[[Job], list[Finding]]]]] = {
    "terraform": [("tofu fmt", tofu_fmt), ("tofu validate", tofu_validate), ("checkov", checkov), ("policy", policy)],
    "cloudformation": [("cfn-lint", cfn_lint), ("checkov", checkov), ("policy", policy)],
    "kubernetes": [("kubeconform", kubeconform), ("checkov", checkov), ("policy", policy)],
    "github_actions": [("actionlint", actionlint), ("checkov", checkov), ("policy", policy)],
}

app = FastAPI(title="Groundplan validator", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/validate")
def validate(body: Request) -> Report:
    for f in body.files:
        if not PATH.fullmatch(f.path) or not f.path.startswith(ROOTS[f.format] + "/"):
            raise HTTPException(422, f"Path not allowed: {f.path}")
    report = Report()
    with _slots, tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as home:
        root = Path(work)
        for f in body.files:
            target = root / f.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f.content)
        for fmt, tools in TOOLS.items():
            paths = sorted(f.path for f in body.files if f.format == fmt)
            if not paths:
                continue
            job = Job(root, Path(home), fmt, paths)
            for name, check in tools:
                try:
                    found = check(job)
                except NotRun as exc:
                    report.tools.append(ToolResult(tool=name, format=fmt, status="not_run", detail=str(exc)))
                    continue
                except (KeyError, TypeError, AttributeError) as exc:
                    detail = f"Unexpected output: {type(exc).__name__} {exc}"
                    report.tools.append(ToolResult(tool=name, format=fmt, status="not_run", detail=detail))
                    continue
                errors = sum(f.severity == "error" for f in found)
                detail = f"{errors} errors, {len(found) - errors} warnings" if found else ""
                report.tools.append(
                    ToolResult(tool=name, format=fmt, status="failed" if errors else "passed", detail=detail)
                )
                report.findings += found
        for f in body.files:
            if f.format == "terraform" and (now := (root / f.path).read_text()) != f.content:
                report.formatted.append(File(path=f.path, content=now))
    return report
