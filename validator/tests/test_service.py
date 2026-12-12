"""Runs inside the validator image, where the real tools are installed."""

import pytest
from fastapi.testclient import TestClient

import service

client = TestClient(service.app)

GOOD_TF = 'terraform {\n  required_providers {\n    aws = {\n      source  = "hashicorp/aws"\n      version = "~> 6.0"\n    }\n  }\n}\n'
BAD = {
    "terraform": ("terraform/a.tf", 'output "x" {\n  value = aws_vpc.missing.id\n}\n', "tofu validate"),
    "cloudformation": ("cloudformation/a.yaml", "Resources:\n  Q:\n    Type: AWS::SQS::Nope\n", "cfn-lint"),
    "kubernetes": (
        "kubernetes/a.yaml",
        "apiVersion: v1\nkind: Service\nmetadata:\n  name: a\nspec:\n  ports: 80\n",
        "kubeconform",
    ),
    "github_actions": (
        ".github/workflows/a.yml",
        "on: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n    needs: b\n    steps:\n      - run: ls\n",
        "actionlint",
    ),
}


def validate(*files: tuple[str, str, str]) -> dict:
    body = {"files": [{"format": f, "path": p, "content": c} for f, p, c in files]}
    response = client.post("/validate", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def status(report: dict, tool: str) -> str:
    return next(t["status"] for t in report["tools"] if t["tool"] == tool)


@pytest.mark.parametrize("fmt", list(BAD))
def test_each_tool_catches_a_real_mistake(fmt: str) -> None:
    path, content, tool = BAD[fmt]
    report = validate((fmt, path, content))
    assert status(report, tool) == "failed", report
    assert any(f["tool"] == tool and f["file"] == path and f["severity"] == "error" for f in report["findings"])


def test_formats_terraform() -> None:
    report = validate(("terraform", "terraform/a.tf", GOOD_TF.replace("  source  =", "source =")))
    assert report["formatted"] == [{"path": "terraform/a.tf", "content": GOOD_TF}]
    assert status(report, "tofu validate") == "passed"


def test_broken_syntax_fails_and_is_located() -> None:
    report = validate(("terraform", "terraform/a.tf", 'resource "x" {\n'))
    assert status(report, "tofu fmt") == "failed"
    assert report["findings"][0]["line"]


def test_other_providers_and_remote_modules_are_refused() -> None:
    module = 'module "x" {\n  source = "git::https://example.com/x.git"\n}\n'
    provider = 'terraform {\n  required_providers {\n    evil = {\n      source = "someone/evil"\n    }\n  }\n}\n'
    for content in (module, provider):
        assert status(validate(("terraform", "terraform/a.tf", content)), "tofu validate") == "failed"


def test_custom_resources_are_reported_as_unchecked() -> None:
    crd = "apiVersion: example.com/v1\nkind: Widget\nmetadata:\n  name: a\n"
    assert any(f["rule"] == "no-schema" for f in validate(("kubernetes", "kubernetes/a.yaml", crd))["findings"])


@pytest.mark.parametrize(
    "path", ["../a.tf", "/etc/a.tf", "terraform/../../a.tf", "terraform/a.sh", "kubernetes/a.yaml"]
)
def test_rejects_paths(path: str) -> None:
    body = {"files": [{"format": "terraform", "path": path, "content": "x"}]}
    assert client.post("/validate", json=body).status_code == 422


def test_missing_or_slow_tools_are_never_a_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/nowhere")
    tools = validate(("terraform", "terraform/a.tf", GOOD_TF))["tools"]
    assert {t["status"] for t in tools if t["tool"] != "policy"} == {"not_run"}  # policy is built in
    monkeypatch.undo()
    monkeypatch.setattr(service, "TIMEOUT", 0.01)
    monkeypatch.setattr(service, "_limits", lambda: None)
    report = validate(("cloudformation", *BAD["cloudformation"][:2]))
    assert "Timed out" in next(t["detail"] for t in report["tools"] if t["tool"] == "cfn-lint")


SUPPRESSED_CFN = "Resources:\n  Q:\n    Type: AWS::SQS::Queue\n    Metadata:\n      {key}:\n        skip: [x]\n"
PROVISIONER = 'resource "terraform_data" "x" {\n  {block}\n    command = "ls"\n  }\n}\n'
ACTION = "on: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: {uses}\n"


@pytest.mark.parametrize(
    ("fmt", "path", "content", "rule"),
    [
        ("cloudformation", "cloudformation/a.yaml", SUPPRESSED_CFN.replace("{key}", "checkov"), "no-suppression"),
        ("cloudformation", "cloudformation/a.yaml", SUPPRESSED_CFN.replace("{key}", '"cfn-lint"'), "no-suppression"),
        (
            "cloudformation",
            "cloudformation/a.yaml",
            SUPPRESSED_CFN.replace("{key}", r'"cfn\x2dlint"'),
            "no-suppression",
        ),
        ("kubernetes", "kubernetes/a.yaml", "metadata:\n  annotations:\n    checkov.io/skip1: x\n", "no-suppression"),
        ("terraform", "terraform/a.tf", "# checkov:skip=CKV_AWS_16: later\n", "no-suppression"),
        (
            "terraform",
            "terraform/a.tf",
            'resource "terraform_data" "x" {\n  provisioner "local-exec" {\n    command = "ls"\n  }\n}\n',
            "no-provisioners",
        ),
        *(
            ("terraform", "terraform/a.tf", PROVISIONER.replace("{block}", block), "no-provisioners")
            for block in (
                '/* x */ provisioner "local-exec" {',
                'provisioner /* x */ "local-exec" {',
                'provisioner "local-exec" /* x\n ** */ {',
                "provisioner local-exec {",
                r'provisioner "\u006cocal-exec" {',
            )
        ),
        ("github_actions", ".github/workflows/a.yml", ACTION.replace("{uses}", "unknown/thing@v1"), "untrusted-action"),
        ("github_actions", ".github/workflows/a.yml", ACTION.replace("{uses}", "docker://alpine"), "untrusted-action"),
        *(
            ("terraform", "terraform/a.tf", text, "no-remote-state")
            for text in (
                'terraform {\n  backend "http" {\n    address = "https://x.example"\n  }\n}\n',
                'terraform {\n  backend /* x */ s3 { bucket = "someone-elses" }\n}\n',
                'terraform {\n  cloud {\n    organization = "x"\n  }\n}\n',
                'terraform {\n  backend "s3" { /* } */ bucket = "someone-elses" }\n}\n',
                'data "terraform_remote_state" "x" {\n  backend = "http"\n}\n',
                'data "\\u0074erraform_remote_state" "x" {\n  backend = "http"\n}\n',
            )
        ),
        *(
            ("terraform", "terraform/a.tf", text, "no-host-files")
            for text in (
                "locals {\n  k = file(pathexpand(var.p))\n}\n",
                'locals {\n  k = templatefile /* x */ ("t", {})\n}\n',
                'locals {\n  k = "${filebase64("~/.ssh/id_rsa")}"\n}\n',
                'resource "aws_s3_object" "x" {\n  bucket = "b"\n  key    = "k"\n  source = var.p\n}\n',
                'resource "aws_lambda_function" "x" {\n  filename = "~/.aws/credentials"\n}\n',
                # Line comments between a name and "(" are legal inside brackets.
                'locals {\n  env = try(file # c\n  ("/proc/self/environ"), "")\n}\n',
                'locals {\n  x = [file // c\n("/x")]\n}\n',
                "locals {\n  x = <<-EOT\n    ${file(var.p)}\n  EOT\n}\n",
                # Any path, including ones shaped like a provider address.
                'resource "aws_s3_object" "x" {\n  source = "./secrets/prod"\n}\n',
                'resource "aws_s3_object" "x" {\n  source = "secrets/key"\n}\n',
                # Braces in strings, interpolations, heredocs and comments can't end the block early.
                'resource "aws_s3_object" "x" {\n  key = "}"\n  source = var.p\n}\n',
                'resource "aws_s3_object" "x" {\n  key = "${ {a = "}"}["a"] }"\n  source = var.p\n}\n',
                'resource "aws_s3_object" "x" {\n  content = <<EOT\n}\n}\nEOT\n  source = var.p\n}\n',
                'resource "aws_s3_object" "x" { # }\n  /* } */ source = var.p\n}\n',
            )
        ),
        *(
            ("terraform", "terraform/a.tf", text, "no-endpoint-override")
            for text in (
                'provider "aws" {\n  endpoints {\n    sts = "https://x.example"\n  }\n}\n',
                'provider "aws" {\n  http_proxy = "http://x.example:8080"\n}\n',
                'provider "aws" {\n  insecure /* x */ = true\n}\n',
            )
        ),
        *(
            ("github_actions", ".github/workflows/a.yml", ACTION.replace("on: push", on), "no-pull-request-target")
            for on in (
                "on: pull_request_target",
                "on: [push, pull_request_target]",
                "on:\n  pull_request_target:\n    types: [opened]",
                "x: &t pull_request_target\non: *t",
            )
        ),
    ],
)
def test_policy_blocks_bypasses(fmt: str, path: str, content: str, rule: str) -> None:
    report = validate((fmt, path, content))
    assert status(report, "policy") == "failed"
    assert rule in {f["rule"] for f in report["findings"] if f["severity"] == "error"}


def test_policy_allows_mentions_of_provisioners() -> None:
    text = '# The provisioner runs later.\nlocals {\n  provisioner = { a = "b" }\n}\n'
    assert status(validate(("terraform", "terraform/a.tf", text)), "policy") == "passed"


@pytest.mark.parametrize(
    "text",
    [
        'terraform {\n  backend "s3" {\n    # configured at init\n  }\n}\n',
        'terraform {\n  cloud {}\n  required_providers {\n    aws = { source = "hashicorp/aws", version = "~> 6.0" }\n  }\n}\n',
        'resource "aws_cloudwatch_event_rule" "x" {\n  event_pattern = jsonencode({ source = ["aws.ec2"] })\n}\n',
        'resource "aws_vpc" "x" {\n  cidr_block = "10.0.0.0/16"\n  tags = {\n    source = "terraform"\n  }\n}\n',
        'resource "aws_s3_object_copy" "x" {\n  bucket = "b"\n  key    = "k"\n  source = "other/key"\n}\n',
        '# file(x) and backend "http" { in a comment\nlocals {\n  d = "reads file(x) as text" // provisioner "x" {\n}\n',
        'locals {\n  backend     = { cloud = "aws" }\n  source_hash = "abc"\n}\n',
    ],
)
def test_policy_allows_ordinary_terraform(text: str) -> None:
    """Empty partial backends, provider sources, values that happen to be called `source`, and
    words in comments or plain strings are normal and must pass."""
    assert status(validate(("terraform", "terraform/a.tf", text)), "policy") == "passed"


def test_policy_allows_trusted_actions_and_survives_alias_loops() -> None:
    ok = ACTION.replace("{uses}", "actions/checkout@v4")
    assert status(validate(("github_actions", ".github/workflows/a.yml", ok)), "policy") == "passed"
    assert status(validate(("kubernetes", "kubernetes/a.yaml", "a: &x\n  b: *x\n")), "policy") == "passed"
