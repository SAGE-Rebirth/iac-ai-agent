# Scanning AWS accounts

Scans use a read-only role in the scanned account. Customers never share keys.

## Set up the server once
The server needs an AWS identity of its own to assume those roles.
- **On AWS:** attach an IAM role to the host and leave the `AWS_*` settings empty.
- **Elsewhere:** create an IAM user and put its keys in `.env`.

Give that identity only this permission:
```json
{
  "Version": "2012-10-17",
  "Statement": [{ "Effect": "Allow", "Action": "sts:AssumeRole", "Resource": "*" }]
}
```
The API also needs to reach AWS over the network, as it does in the default Compose setup.

## Connect an account
1. In **Connections**, add an AWS connection and download its role template.
2. Deploy the template as a CloudFormation stack in the account to scan.
3. Paste the stack's `RoleArn` output and select **Test the scan**.

The template contains an external ID that's unique to the connection, so no other workspace can use the role. Each scan first tries a made-up external ID and refuses any role that accepts it; that shows up in CloudTrail as one denied `AssumeRole`. To revoke access, delete the stack.

## What's read
VPCs, subnets, security groups, EC2 instances, RDS databases, S3 bucket names, ECS services, Lambda functions, load balancers, DynamoDB table names and SQS queues, in one region. Environment variables, user data and stored data aren't kept. If a service is denied, the scan carries on and lists the gap.
