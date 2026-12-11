"""Read-only AWS inventory through a customer-owned role.

Collectors copy named fields only. Anything that can carry secrets, such as Lambda environment
variables or EC2 user data, never enters the process output.
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.security import new_token
from app.sources.repo import SourceError

ROLE_ARN = re.compile(r"arn:aws(?:-us-gov|-cn)?:iam::\d{12}:role/[\w+=,.@/-]{1,512}")
REGION = re.compile(r"[a-z]{2}(?:-[a-z]+){1,2}-\d")
MAX_PER_TYPE = 100

READ_ACTIONS = [
    "ec2:DescribeVpcs", "ec2:DescribeSubnets", "ec2:DescribeSecurityGroups", "ec2:DescribeInstances",
    "rds:DescribeDBInstances", "s3:ListAllMyBuckets", "ecs:ListClusters", "ecs:ListServices",
    "ecs:DescribeServices", "lambda:ListFunctions", "elasticloadbalancing:DescribeLoadBalancers",
    "dynamodb:ListTables", "sqs:ListQueues",
]  # fmt: skip


@dataclass
class Inventory:
    region: str
    resources: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    gaps: list[str] = field(default_factory=list)


def _pages(client: Any, operation: str, key: str, **kwargs: Any) -> Iterator[Any]:
    for page in client.get_paginator(operation).paginate(**kwargs):
        yield from page.get(key, [])


def _pick(item: dict[str, Any], *keys: str) -> dict[str, Any]:
    picked = {k: item[k] for k in keys if item.get(k) not in (None, [], "")}
    name = next((t["Value"] for t in item.get("Tags", []) if t.get("Key") == "Name"), None)
    return picked | ({"Name": name} if name else {})


def _rules(group: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"protocol": r["IpProtocol"], "from": r.get("FromPort"), "to": r.get("ToPort"),
         "cidrs": [c["CidrIp"] for c in r.get("IpRanges", [])],
         "groups": [g["GroupId"] for g in r.get("UserIdGroupPairs", [])]}
        for r in group.get("IpPermissions", [])
    ]  # fmt: skip


def _ecs(client: Any) -> Iterator[dict[str, Any]]:
    for cluster in _pages(client, "list_clusters", "clusterArns"):
        arns = list(_pages(client, "list_services", "serviceArns", cluster=cluster))
        for i in range(0, len(arns), 10):
            for s in client.describe_services(cluster=cluster, services=arns[i : i + 10])["services"]:
                yield _pick(s, "serviceName", "clusterArn", "launchType", "desiredCount", "taskDefinition")


def _collectors(client: Callable[[str], Any]) -> dict[str, Callable[[], Iterator[dict[str, Any]]]]:
    def ec2(op: str, key: str, *keys: str) -> Iterator[dict[str, Any]]:
        return (_pick(x, *keys) for x in _pages(client("ec2"), op, key))

    return {
        "vpcs": lambda: ec2("describe_vpcs", "Vpcs", "VpcId", "CidrBlock", "IsDefault"),
        "subnets": lambda: ec2(
            "describe_subnets", "Subnets",
            "SubnetId", "VpcId", "CidrBlock", "AvailabilityZone", "MapPublicIpOnLaunch",
        ),
        "security_groups": lambda: (
            _pick(g, "GroupId", "GroupName", "VpcId") | {"ingress": _rules(g)}
            for g in _pages(client("ec2"), "describe_security_groups", "SecurityGroups")
        ),
        "instances": lambda: (
            _pick(i, "InstanceId", "InstanceType", "SubnetId", "VpcId", "ImageId")
            for r in _pages(client("ec2"), "describe_instances", "Reservations")
            for i in r["Instances"]
        ),
        "databases": lambda: (
            _pick(d, "DBInstanceIdentifier", "Engine", "EngineVersion", "DBInstanceClass",
                  "AllocatedStorage", "MultiAZ", "StorageEncrypted", "PubliclyAccessible")
            for d in _pages(client("rds"), "describe_db_instances", "DBInstances")
        ),
        "buckets": lambda: ({"Name": b["Name"]} for b in client("s3").list_buckets()["Buckets"]),
        "ecs_services": lambda: _ecs(client("ecs")),
        "functions": lambda: (
            _pick(f, "FunctionName", "Runtime", "MemorySize", "Timeout")
            for f in _pages(client("lambda"), "list_functions", "Functions")
        ),
        "load_balancers": lambda: (
            _pick(b, "LoadBalancerName", "Scheme", "Type", "VpcId")
            for b in _pages(client("elbv2"), "describe_load_balancers", "LoadBalancers")
        ),
        "tables": lambda: ({"Name": t} for t in _pages(client("dynamodb"), "list_tables", "TableNames")),
        "queues": lambda: ({"Url": q} for q in _pages(client("sqs"), "list_queues", "QueueUrls")),
    }  # fmt: skip


def requires_external_id(sts: Any, role_arn: str) -> bool:
    """False when the role accepts a made-up external ID. Such a role trusts this server whoever is
    asking, so one workspace could point at a role that belongs to someone else."""
    try:
        sts.assume_role(RoleArn=role_arn, RoleSessionName="groundplan-check", ExternalId=new_token())
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") == "AccessDenied":
            return True
        raise
    return False


def assume_role(role_arn: str, external_id: str, region: str) -> boto3.Session:
    try:
        sts = boto3.client("sts", region_name=region)
        if not requires_external_id(sts, role_arn):
            raise SourceError("That role doesn't check the external ID. Use the connection's role template.")
        creds = sts.assume_role(
            RoleArn=role_arn, RoleSessionName="groundplan-scan", ExternalId=external_id, DurationSeconds=900
        )["Credentials"]
    except (ClientError, BotoCoreError) as exc:
        raise SourceError(
            "Couldn't assume the AWS role. Check its trust policy, its external ID, and that this "
            "server has AWS credentials of its own."
        ) from exc
    return boto3.Session(
        aws_access_key_id=creds["AccessKeyId"], aws_secret_access_key=creds["SecretAccessKey"],
        aws_session_token=creds["SessionToken"], region_name=region,
    )  # fmt: skip


def scan(session: boto3.Session, region: str) -> Inventory:
    config = Config(connect_timeout=5, read_timeout=15, retries={"max_attempts": 3, "mode": "standard"})
    inventory = Inventory(region)
    for kind, collect in _collectors(lambda s: session.client(s, config=config)).items():
        found: list[dict[str, Any]] = []
        try:
            for item in collect():
                if len(found) == MAX_PER_TYPE:
                    inventory.gaps.append(f"{kind}: only the first {MAX_PER_TYPE} were read")
                    break
                found.append(item)
        except ClientError as exc:
            inventory.gaps.append(f"{kind}: {exc.response.get('Error', {}).get('Code', 'error')}")
        except BotoCoreError as exc:
            inventory.gaps.append(f"{kind}: {type(exc).__name__}")
        if found:
            inventory.resources[kind] = found
    return inventory


def role_template(principal_arn: str, external_id: str) -> dict[str, Any]:
    """CloudFormation template for the read-only role a customer creates."""
    return {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Description": "Read-only role for Groundplan inventory scans",
        "Resources": {
            "ScanRole": {
                "Type": "AWS::IAM::Role",
                "Properties": {
                    "AssumeRolePolicyDocument": {
                        "Version": "2012-10-17",
                        "Statement": [{
                            "Effect": "Allow",
                            "Principal": {"AWS": principal_arn},
                            "Action": "sts:AssumeRole",
                            "Condition": {"StringEquals": {"sts:ExternalId": external_id}},
                        }],
                    },
                    "Policies": [{
                        "PolicyName": "inventory",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": [{"Effect": "Allow", "Action": READ_ACTIONS, "Resource": "*"}],
                        },
                    }],
                },
            }
        },
        "Outputs": {"RoleArn": {"Value": {"Fn::GetAtt": ["ScanRole", "Arn"]}}},
    }  # fmt: skip
