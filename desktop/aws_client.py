"""AWS is opt-in for a live session. Only finalized text reaches Lambda."""
import json
import sys
from pathlib import Path


class LambdaTranslation:
    def __init__(self, client):
        self.client = client

    @staticmethod
    def connect(*, sam=False):
        sdk = Path(sys.prefix).parent / "aws-sdk"
        if sdk.is_dir():
            sys.path.insert(0, str(sdk))
        import boto3
        from botocore.config import Config
        if sam:
            from botocore import UNSIGNED
            config = Config(signature_version=UNSIGNED, proxies={}, connect_timeout=2,
                            read_timeout=95, ignore_configured_endpoint_urls=True,
                            retries={"total_max_attempts": 1})
            client = boto3.Session().client("lambda", region_name="us-east-1",
                                            endpoint_url="http://127.0.0.1:3001", config=config)
            return LambdaTranslation(client)
        session = boto3.Session()
        if not session.region_name or not session.get_credentials():
            raise RuntimeError("Missing AWS session")
        config = Config(connect_timeout=4, read_timeout=65, retries={"total_max_attempts": 1},
                        ignore_configured_endpoint_urls=True)
        return LambdaTranslation(session.client("lambda", config=config))

    def __call__(self, language, text):
        response = self.client.invoke(
            FunctionName="relay-quickmt", InvocationType="RequestResponse",
            Payload=json.dumps({"language": language, "text": text}).encode())
        with response["Payload"] as body:
            if response.get("FunctionError") or response["StatusCode"] != 200:
                raise RuntimeError("Translation unavailable")
            value = json.loads(body.read()).get("translation")
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError("Invalid translation")
        return value.strip()
