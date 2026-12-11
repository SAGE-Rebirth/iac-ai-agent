"""Scripted model for demo mode.

Replies come from `scenario/`, so it doesn't interpret the user's request and the product says so.
Everything around it is real: the Flow, guardrails, validators and repair loop. The first draft
contains genuine mistakes that the validators catch.
"""

import json
import time
from pathlib import Path
from typing import Any

from crewai import BaseLLM
from pydantic import PrivateAttr

from app.agent.schemas import PATH_RULES, Format
from app.llm.factory import CallContext

SCENARIO = Path(__file__).parent / "scenario"


def scenario_request() -> str:
    return (SCENARIO / "request.txt").read_text().strip()


def _load(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((SCENARIO / f"{name}.json").read_text())
    return loaded


def _files(revision: int, fmt: Format) -> list[dict[str, str]]:
    root = SCENARIO / f"r{revision}"
    paths = sorted(p for p in root.rglob("*") if p.is_file())
    named = [(p.relative_to(root).as_posix().replace("github/", ".github/", 1), p) for p in paths]
    return [{"path": n, "content": p.read_text()} for n, p in named if PATH_RULES[fmt].fullmatch(n)]


def scripted_reply(context: CallContext) -> dict[str, Any]:
    formats = {f.value for f in context.formats}
    if context.step == "plan":
        plan = _load("plan")
        plan["files"] = [f for f in plan["files"] if f["format"] in formats]
        plan["resources"] = [r for r in plan["resources"] if r["format"] in formats]
        ids = {r["id"] for r in plan["resources"]}
        for r in plan["resources"]:
            r["depends_on"] = [d for d in r["depends_on"] if d in ids]
        return plan
    if context.step in ("generate", "repair") and context.fmt:
        revision = context.revision + (context.step == "repair")
        notes: dict[str, str] = _load("notes")[context.step]
        return {"files": _files(revision, context.fmt), "notes": notes[context.fmt.value]}
    if context.step == "review":
        review = _load("review")
        prefixes = {"terraform": "terraform/", "cloudformation": "cloudformation/",
                    "kubernetes": "kubernetes/", "github_actions": ".github/"}  # fmt: skip
        kept = tuple(prefixes[f] for f in formats)
        review["items"] = [i for i in review["items"] if i["file"] is None or i["file"].startswith(kept)]
        return review
    return _load(context.step)


class DemoLLM(BaseLLM):
    _reply: str = PrivateAttr(default="")
    _delay: float = PrivateAttr(default=0.0)

    @classmethod
    def for_call(cls, context: CallContext, delay: float) -> "DemoLLM":
        llm = cls(model="demo/scripted")
        llm._reply = json.dumps(scripted_reply(context))
        llm._delay = delay
        return llm

    def call(self, *args: Any, **kwargs: Any) -> str:
        time.sleep(self._delay)
        return self._reply

    def supports_function_calling(self) -> bool:
        return False
