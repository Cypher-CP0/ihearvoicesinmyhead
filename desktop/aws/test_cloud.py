"""Offline checks for the Lambda path. Uses no AWS credentials or microphone."""
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import handler
import deploy
from aws_client import LambdaTranslation
from quickmt import Translator


class CloudTest(unittest.TestCase):
    def test_sam_uses_loopback_even_if_an_endpoint_is_configured(self):
        from botocore import UNSIGNED
        with patch.dict(os.environ, {"AWS_ENDPOINT_URL": "https://example.invalid",
                                     "AWS_EC2_METADATA_DISABLED": "true"}):
            client = LambdaTranslation.connect(sam=True).client
        self.assertEqual(client.meta.endpoint_url, "http://127.0.0.1:3001")
        self.assertEqual(client.meta.config.signature_version, UNSIGNED)
        self.assertEqual(client.meta.config.proxies, {})

    def test_private_request_contains_text_only(self):
        client = Mock()
        client.invoke.return_value = {"StatusCode": 200, "Payload": io.BytesIO(b'{"translation":"hello"}')}
        self.assertEqual(LambdaTranslation(client)("ja", "こんにちは"), "hello")
        args = client.invoke.call_args.kwargs
        self.assertEqual(args["FunctionName"], "relay-quickmt")
        self.assertEqual(json.loads(args["Payload"]), {"language": "ja", "text": "こんにちは"})

    def test_function_error_not_returned_as_caption(self):
        client = Mock()
        client.invoke.return_value = {"StatusCode": 200, "FunctionError": "Unhandled",
                                      "Payload": io.BytesIO(b'{"errorMessage":"exception"}')}
        with self.assertRaises(RuntimeError):
            LambdaTranslation(client)("en", "hello")

    def test_fails_closed_on_missing_credits(self):
        plan = {"accountPlanType": "FREE", "accountPlanStatus": "ACTIVE",
                "accountPlanRemainingCredits": {"amount": 100, "unit": "USD"}}
        self.assertEqual(deploy.check_plan(plan), 100)
        for change in [{"accountPlanType": "PAID"}, {"accountPlanStatus": "EXPIRED"},
                       {"accountPlanRemainingCredits": {}},
                       {"accountPlanRemainingCredits": {"amount": 0, "unit": "USD"}}]:
            with self.assertRaises(SystemExit):
                deploy.check_plan(plan | change)

    def test_bad_request_never_loads_weights(self):
        with patch.object(handler, "translator") as load:
            for lang, text in [("ja", " "), ("en", []), ("es", "test"), ("en", "x"*2001)]:
                with self.assertRaises(ValueError):
                    handler.translate({"language": lang, "text": text}, None)
            load.assert_not_called()

    @unittest.skipUnless(os.environ.get("RELAY_TEST_MODELS"), "Requires local QuickMT models")
    def test_both_languages(self):
        folder = Path(os.environ["RELAY_TEST_MODELS"])
        # Use the local verified files instead of downloading into Lambda scratch storage.
        with patch.object(handler, "install") as fetch, patch.object(
            handler, "Translator", side_effect=lambda path: Translator(folder / path.name)
        ):
            handler.translator.cache_clear()
            for language, message, expected in [("en", "Good morning.", "[ぁ-ヿ一-鿿]"),
                                                ("ja", "おはようございます。", "[a-zA-Z]")]:
                result = handler.translate({"language": language, "text": message}, None)
                self.assertRegex(result["translation"], expected)
            self.assertEqual(fetch.call_count, 2)
            handler.translator.cache_clear()


if __name__ == "__main__":
    unittest.main()
