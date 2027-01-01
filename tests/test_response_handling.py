import unittest
from contextlib import contextmanager
from unittest.mock import patch

import requests

from defillama_sdk import ApiError, ApiKeyRequiredError, DefiLlama, NotFoundError, RateLimitError
from defillama_sdk.client import BaseClient


KEY = "synthetic-test-key"


class ResponseHandlingTests(unittest.TestCase):
    def setUp(self):
        self.client = DefiLlama({"api_key": KEY, "timeout": 1250})

    @contextmanager
    def reply(self, status, body=b"", retry_after=None, calls=1, reason=None, encoding="utf-8"):
        response = requests.Response()
        response.status_code = status
        response.reason = reason
        response._content = body
        response.encoding = encoding
        if retry_after is not None:
            response.headers["Retry-After"] = retry_after

        session = requests.Session()
        session.trust_env = False  # Skip proxy and netrc lookups.
        with patch("requests.sessions.Session", return_value=session), \
                patch.object(requests.Session, "send", side_effect=[response]) as send:
            yield send
            self.assertEqual(send.call_count, calls)

    def test_usage_requires_key_before_request(self):
        with self.reply(200, calls=0), self.assertRaises(ApiKeyRequiredError):
            DefiLlama().account.getUsage()

    def test_usage_request_and_success(self):
        with self.reply(200, b'{"creditsLeft": 42}') as send:
            self.assertEqual(self.client.account.getUsage(), {"creditsLeft": 42})
        request = send.call_args.args[0]
        self.assertEqual(request.method, "GET")
        self.assertTrue(request.url == f"https://pro-api.llama.fi/usage/{KEY}")
        self.assertEqual(request.headers["Accept"], "application/json")
        self.assertEqual(send.call_args.kwargs["timeout"], 1.25)

    def test_usage_not_found_names_only_the_logical_endpoint(self):
        with self.reply(404), self.assertRaises(NotFoundError) as error:
            self.client.account.getUsage()
        self.assertTrue(str(error.exception) == str(NotFoundError("/usage")))

    def test_usage_api_error_preserves_body(self):
        reason = f"Failed to fetch https://pro-api.llama.fi/usage/{KEY}"
        for body, expected in [(b'{"error":"busy"}', {"error": "busy"}), (b"busy", "busy")]:
            with self.subTest(body=body):
                with self.reply(500, body, reason=reason), self.assertRaises(ApiError) as error:
                    self.client.account.getUsage()
                self.assertEqual(error.exception.status_code, 500)
                self.assertEqual(error.exception.response, expected)
                self.assertFalse(KEY in str(error.exception))
                self.assertFalse(KEY in repr(error.exception))

    def test_usage_errors_survive_invalid_body_encoding(self):
        cases = [(404, NotFoundError, None), (429, RateLimitError, "120"), (500, ApiError, None)]
        for status, error_type, retry_after in cases:
            with self.subTest(status=status):
                with self.reply(status, b"busy", retry_after, encoding="idna"):
                    with self.assertRaises(error_type) as error:
                        self.client.account.getUsage()
                if status == 429:
                    self.assertEqual(error.exception.retry_after, 120)
                elif status == 500:
                    self.assertEqual(error.exception.status_code, 500)
                    self.assertEqual(error.exception.response, "busy")

    def test_get_preserves_error_reason(self):
        with self.reply(503, reason="Service Unavailable"), self.assertRaises(ApiError) as error:
            self.client.tvl.getProtocols()
        self.assertEqual(str(error.exception), "API request failed: Service Unavailable")

    def test_retry_after_seconds(self):
        for header, expected in [("0", 0), ("007", 7), ("120", 120)]:
            with self.subTest(header=header):
                with self.reply(429, retry_after=header), self.assertRaises(RateLimitError) as error:
                    self.client.account.getUsage()
                self.assertEqual(error.exception.retry_after, expected)
                self.assertFalse(KEY in str(error.exception))

    def test_invalid_or_missing_retry_after(self):
        headers = [
            None, "", "-1", "+2", "1.5", "later", "²", "１２", "9" * 5000,
            "Mon, 01 Jan 99999999999999999999 00:00:05 GMT",
            "Mon, 01 Jan 2024 00:00:05 GMT trailing text",
            "Mon, 01 Jan 2024 00:00:05 PST",
            "Tue, 01 Jan 2024 00:00:05 GMT",
            "Sat, 31 Dec 2016 23:59:61 GMT",
            "Sat, 31 Dec 2016 22:00:60 GMT",
        ]
        for header in headers:
            with self.subTest(header=header and header[:50]):
                with self.reply(429, retry_after=header), self.assertRaises(RateLimitError) as error:
                    self.client.tvl.getProtocols()
                self.assertIsNone(error.exception.retry_after)

    def test_retry_after_dates_in_utc(self):
        dates = [
            ("Mon, 01 Jan 2024 00:00:05 GMT", 5),
            ("Monday, 01-Jan-24 00:00:05 GMT", 5),
            ("Mon Jan  1 00:00:01 2024", 1),
            ("Sun, 31 Dec 2023 23:59:55 GMT", 0),
            ("Sat, 31 Dec 2016 23:59:59 GMT", 0),
            ("Sat, 31 Dec 2016 23:59:60 GMT", 0),
            ("Tuesday, 01-Jan-69 00:00:00 GMT", 1420156800),
            ("Tue, 01 Jan 2069 00:00:00 GMT", 1420156800),
            ("Monday, 01-Jan-74 00:00:00 GMT", 1577923200),
            ("Tuesday, 01-Jan-74 00:00:01 GMT", 0),
            ("Wednesday, 01-Jan-75 00:00:00 GMT", 0),
            ("Sat, 01 Jan 0050 00:00:00 GMT", 0),
        ]
        # 2024-01-01 00:00:00.750 UTC, independent of the host time zone.
        with patch("time.time", return_value=1704067200.75):
            for method, call in [
                ("GET", self.client.tvl.getProtocols),
                ("POST", lambda: BaseClient().post("/query", {})),
                ("usage", self.client.account.getUsage),
            ]:
                for header, expected in dates:
                    with self.subTest(method=method, header=header):
                        with self.reply(429, retry_after=header) as send:
                            with self.assertRaises(RateLimitError) as error:
                                call()
                        self.assertEqual(send.call_args.args[0].method, "POST" if method == "POST" else "GET")
                        self.assertEqual(error.exception.retry_after, expected)

    def test_retry_after_preserves_fraction_for_distant_date(self):
        header = "Thu, 01 Jan 2099 00:00:05 GMT"
        with patch("time.time", return_value=1704067200.9999998):
            with self.reply(429, retry_after=header), self.assertRaises(RateLimitError) as error:
                self.client.tvl.getProtocols()
        self.assertEqual(error.exception.retry_after, 2366841605)

    def test_error_body_with_nul_in_charset(self):
        for status, call in [(500, self.client.account.getUsage), (503, self.client.tvl.getProtocols)]:
            for body, expected in [(b'{"error":"busy"}', {"error": "busy"}), (b"busy\xff", "busy\ufffd")]:
                with self.subTest(status=status, body=body):
                    with self.reply(status, body, encoding="utf-8\0bad"), self.assertRaises(ApiError) as error:
                        call()
                    self.assertEqual(error.exception.status_code, status)
                    self.assertEqual(error.exception.response, expected)

    def test_deep_error_body(self):
        import json

        depth = 2000
        text = "[" * depth + "0" + "]" * depth
        try:
            json.loads(text)
            expected_type = list
        except RecursionError:
            expected_type = str
        for encoding in ("utf-8", "idna"):
            with self.subTest(encoding=encoding):
                with self.reply(500, text.encode(), encoding=encoding), self.assertRaises(ApiError) as error:
                    self.client.account.getUsage()
                value = error.exception.response
                self.assertIs(type(value), expected_type)
                if expected_type is str:
                    self.assertEqual(value, text)
                else:
                    for _ in range(depth):
                        self.assertIs(type(value), list)
                        self.assertEqual(len(value), 1)
                        value = value[0]
                    self.assertEqual(value, 0)

    def test_primary_recursion_keeps_latin1_text_without_reparsing(self):
        text = '{"error": "café"}'
        with self.reply(500, text.encode("latin-1"), encoding="latin-1"):
            with patch.object(requests.Response, "json", side_effect=RecursionError) as parse:
                with patch("json.loads") as reparse, self.assertRaises(ApiError) as error:
                    self.client.account.getUsage()
        parse.assert_called_once()
        reparse.assert_not_called()
        self.assertEqual(error.exception.response, text)

    def test_preserves_requests_error_body_types_and_encoding(self):
        import sys

        limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
        zeros = limit or 5000
        text = '{"café": 1' + "0" * zeros + "}"
        cases = [
            ("latin-1", text.encode("latin-1"), text if limit else {"café": 10 ** zeros}),
            ("latin-1", b'{"error":"caf\xe9"}', {"error": "café"}),
            ("latin-1", b"caf\xe9", "café"),
            (None, '{"error":"busy"}'.encode("utf-16-le"), {"error": "busy"}),
            ("utf-8", b"null", None),
            ("utf-8", b"false", False),
            ("utf-8", b"0", 0),
            ("utf-8", b"0.0", 0.0),
            ("utf-8", b'""', ""),
        ]
        for encoding, body, expected in cases:
            with self.subTest(encoding=encoding, prefix=body[:16]):
                with self.reply(500, body, encoding=encoding), self.assertRaises(ApiError) as error:
                    self.client.account.getUsage()
                self.assertIs(type(error.exception.response), type(expected))
                self.assertEqual(error.exception.response, expected)
