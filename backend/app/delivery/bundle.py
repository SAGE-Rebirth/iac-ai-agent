import io
import re
import zipfile

from app.agent.schemas import Report, RunState


def validation_markdown(state: RunState, report: Report, *, demo: bool) -> str:
    lines = ["# Validation report", ""]
    if demo:
        lines += ["> Generated in demo mode from scripted model replies. The validators ran for real.", ""]
    result = "Every validator passed." if report.clean else "**Needs attention.** See the results below."
    lines += [result, "", "| Format | Tool | Result | Detail |", "|---|---|---|---|"]
    lines += [
        f"| {t.format} | {_cell(t.tool)} | {t.status.replace('_', ' ')} | {_cell(t.detail)} |" for t in report.tools
    ]
    if report.findings:
        lines += ["", "| Severity | Location | Rule | Message |", "|---|---|---|---|"]
        for f in report.findings:
            where = f"{f.file}:{f.line}" if f.line else f.file
            lines.append(f"| {f.severity} | {_cell(where)} | {_cell(f'{f.tool} {f.rule}')} | {_cell(f.message)} |")
    if state.plan:
        lines += ["", "## Assumptions", *[f"- {_literal(a)}" for a in state.plan.assumptions]]
    return "\n".join(lines) + "\n"


def _literal(text: str) -> str:
    """Text a model or validator wrote, shown as-is. This report becomes a pull request body, where a
    markdown image or HTML tag would make GitHub fetch any URL, carrying whatever the model put in it.
    Nothing inside a code span is rendered, and the fence outgrows any backticks in the text."""
    text = " ".join(text.split())
    if not text:
        return ""
    fence = "`" * (max((len(run) for run in re.findall(r"`+", text)), default=0) + 1)
    return f"{fence} {text} {fence}"


def _cell(text: str) -> str:
    """A table cell. GFM splits cells at a pipe before it sees code spans, and a backslash in front of
    the pipe can itself be escaped, so pipes are swapped for a look-alike that never splits."""
    return _literal(text.replace("|", "\u00a6"))


def zip_bundle(files: dict[str, str], validation: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in sorted(files.items()):
            archive.writestr(path, content)
        archive.writestr("VALIDATION.md", validation)
    return buffer.getvalue()
