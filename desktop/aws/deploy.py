"""Create a private Relay function in the current Free Plan project."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(sys.prefix).parent / "aws-sdk"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from aws_client import LambdaTranslation

NAME = "relay-quickmt"
ROLE = "relay-quickmt-runtime"
TRUST = {"Version": "2012-10-17", "Statement": [{
    "Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"},
    "Action": "sts:AssumeRole",
}]}


def check_plan(plan):
    credits = plan.get("accountPlanRemainingCredits") or {}
    if (plan.get("accountPlanType") != "FREE" or plan.get("accountPlanStatus") != "ACTIVE"
            or credits.get("unit") != "USD" or (credits.get("amount") or 0) <= 0):
        raise SystemExit("An active Free Plan with remaining USD credits is required. No changes made.")
    return credits["amount"]


def deploy(session, archive):
    if not session.region_name or not session.get_credentials():
        raise SystemExit("No AWS project session. Sign in and set the project region first.")
    config = Config(ignore_configured_endpoint_urls=True, connect_timeout=8, read_timeout=130)
    plan = session.client("freetier", region_name="us-east-1", config=config).get_account_plan_state()
    print("Free Plan balance (USD)", check_plan(plan), "region", session.region_name)
    if not archive:
        return
    code = archive.read_bytes()
    if not 0 < len(code) <= 50 * 1024**2:
        raise ValueError("Invalid package size")
    print("Package SHA256", hashlib.sha256(code).hexdigest())
    client = session.client("lambda", config=config)
    try:
        client.get_function_configuration(FunctionName=NAME)
    except client.exceptions.ResourceNotFoundException:
        pass
    else:
        raise SystemExit("A function with that name already exists. No changes made.")
    iam = session.client("iam", config=config)
    # No AWS data access or log policies. The role is newly created for this function.
    role = iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=json.dumps(TRUST))["Role"]
    print("Created execution role", ROLE)
    for i in range(12):
        try:
            client.create_function(
                FunctionName=NAME, Role=role["Arn"], Runtime="python3.12",
                Architectures=["x86_64"], Handler="handler.translate", Code={"ZipFile": code},
                Timeout=120, MemorySize=3072, EphemeralStorage={"Size": 1536})
            break
        except ClientError as exc:
            if i == 11 or "cannot be assumed" not in exc.response["Error"]["Message"]:
                raise
            time.sleep(5)
    client.get_waiter("function_active_v2").wait(FunctionName=NAME)
    invoke = LambdaTranslation(client)
    for language, message in [("en", "Good morning."), ("ja", "おはようございます。")]:
        result = invoke(language, message)
        if result == message:
            raise RuntimeError("Unexpected smoke test result")
        print(language, "smoke test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", type=Path, help="Path to a trusted ZIP. Omit for read-only preflight.")
    args = parser.parse_args()
    deploy(boto3.Session(), args.create)
