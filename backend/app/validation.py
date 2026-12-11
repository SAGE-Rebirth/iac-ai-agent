"""Client for the validator service, which has no credentials and no internet access."""

import httpx
import structlog

from app.agent.schemas import Format, Report, ToolResult
from app.config import get_settings

log = structlog.get_logger()

REQUIRED_TOOLS: dict[Format, tuple[str, ...]] = {
    Format.terraform: ("tofu fmt", "tofu validate", "checkov", "policy"),
    Format.cloudformation: ("cfn-lint", "checkov", "policy"),
    Format.kubernetes: ("kubeconform", "checkov", "policy"),
    Format.github_actions: ("actionlint", "checkov", "policy"),
}


def validate_files(files: dict[str, tuple[Format, str]]) -> Report:
    """Always reports every required tool. Whatever the service didn't confirm counts as not run."""
    settings = get_settings()
    formats = sorted({fmt for fmt, _ in files.values()})
    body = {"files": [{"path": p, "format": fmt.value, "content": c} for p, (fmt, c) in files.items()]}
    reason = "The validator service didn't report this tool"
    try:
        response = httpx.post(
            f"{settings.validator_url}/validate", json=body, timeout=settings.validator_timeout_seconds
        )
        response.raise_for_status()
        report = Report.model_validate(response.json())
    except (httpx.HTTPError, ValueError) as exc:
        log.error("validator_unavailable", error=str(exc))
        report, reason = Report(tools=[], findings=[]), "The validator service is unavailable"

    reported = {(t.format, t.tool) for t in report.tools}
    for fmt in formats:
        for tool in REQUIRED_TOOLS[fmt]:
            if (fmt, tool) not in reported:
                report.tools.append(ToolResult(tool=tool, format=fmt, status="not_run", detail=reason))
    return report
