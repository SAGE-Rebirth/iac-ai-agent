from datetime import UTC, datetime

import pytest

from app import evals
from app.agent.schemas import Format
from app.db.models import Run
from app.db.session import transaction
from app.evals import Scenario, evaluate
from tests.conftest import fake_report


def test_scores_both_validation_and_relevance() -> None:
    scenario = Scenario(id="s", request="A database", formats=[Format.terraform], expect=["aws_db_instance", "aws_eks"])
    result = evaluate(scenario, lambda files: fake_report(files))
    assert (result.status, result.verdict, result.first_draft_clean) == ("completed", "validated", True)
    assert result.missing == ["aws_eks"]
    assert not result.passed


def test_lease_works_on_a_leap_day(monkeypatch: pytest.MonkeyPatch) -> None:
    leap_day = datetime(2028, 2, 29, tzinfo=UTC)
    monkeypatch.setattr(evals, "utcnow", lambda: leap_day)
    run_id = evals._create(Scenario(id="s", request="A database", formats=[Format.terraform], expect=[]))
    evals._lease(run_id, "w1", {})
    with transaction() as db:
        assert db.get_one(Run, run_id).lease_until > leap_day
