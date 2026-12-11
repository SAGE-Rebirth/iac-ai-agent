import io
import zipfile

from app.agent.schemas import Report, RunState


def validation_markdown(state: RunState, report: Report, *, demo: bool) -> str:
    lines = ["# Validation report", ""]
    if demo:
        lines += ["> Generated in demo mode from scripted model replies. The validators ran for real.", ""]
    result = "Every validator passed." if report.clean else "**Needs attention.** See the results below."
    lines += [result, "", "| Format | Tool | Result | Detail |", "|---|---|---|---|"]
    lines += [f"| {t.format} | {t.tool} | {t.status.replace('_', ' ')} | {_cell(t.detail)} |" for t in report.tools]
    if report.findings:
        lines += ["", "| Severity | Location | Rule | Message |", "|---|---|---|---|"]
        for f in report.findings:
            where = f"{f.file}:{f.line}" if f.line else f.file
            lines.append(f"| {f.severity} | {where} | {f.tool} {f.rule} | {_cell(f.message)} |")
    if state.plan:
        lines += ["", "## Assumptions", *[f"- {a}" for a in state.plan.assumptions]]
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def zip_bundle(files: dict[str, str], validation: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in sorted(files.items()):
            archive.writestr(path, content)
        archive.writestr("VALIDATION.md", validation)
    return buffer.getvalue()
