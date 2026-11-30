"""Oreniva adapter for the frozen rubric after official account denial."""

import http.client
import json
import re
from urllib.parse import urlsplit


ENDPOINT = urlsplit("https://api.oreniva.com/v1")
FENCE = re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\Z", re.IGNORECASE | re.DOTALL)


REASON_LINE = re.compile(r'(?m)^([ \t]*"reason"[ \t]*:[ \t]*")(.*)("[ \t]*,?[ \t]*\r?)$')
UNESCAPED_QUOTE = re.compile(r'(?<!\\)((?:\\\\)*)"')


def parse_result(content, allow_quote_recovery=False):
    if not isinstance(content, str):
        raise ValueError("Judge content is not text")
    content = content.strip()
    fenced = FENCE.fullmatch(content)
    if fenced:
        content = fenced.group(1)

    def unique_fields(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError("duplicate JSON key")
            result[name] = value
        return result

    try:
        return json.loads(content, object_pairs_hook=unique_fields), False
    except json.JSONDecodeError:
        if not allow_quote_recovery:
            raise
        fixed = REASON_LINE.sub(
            lambda line: line[1] + UNESCAPED_QUOTE.sub(lambda quote: quote[1] + '\\"', line[2]) + line[3],
            content,
        )
        if fixed == content:
            raise
        return json.loads(fixed, object_pairs_hook=unique_fields), True


def parse_content(content):
    return parse_result(content)[0]


def create_request(provider, recovery_messages=None):
    def request(address, key, messages, timeout):
        if address != ENDPOINT:
            raise provider.JudgeError("unexpected_relay_endpoint")
        connection = http.client.HTTPSConnection(address.hostname, 443, timeout=timeout)
        try:
            connection.request("POST", address.path + "/chat/completions",
                body=provider.encode({**provider.PROVIDER_FIELDS, "messages": messages}).encode("utf-8"),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            response = connection.getresponse()
            raw = response.read()
        except (OSError, http.client.HTTPException) as exc:
            raise provider.JudgeError(type(exc).__name__, retryable=True) from None
        finally:
            connection.close()
        if response.status != 200:
            raise provider.JudgeError(f"http_{response.status}",
                                      retryable=response.status in (408, 429) or response.status >= 500)
        if key.encode() in raw:
            raise provider.JudgeError("unexpected_credential_echo")
        try:
            result = json.loads(raw)
            if key in provider.encode(result):
                raise provider.JudgeError("unexpected_credential_echo")
            choice = result["choices"][0]
            if result.get("model") != provider.MODEL:
                raise provider.JudgeError("unexpected_response_model")
            if choice["finish_reason"] != "stop":
                code = "finish_reason_length" if choice["finish_reason"] == "length" else "unexpected_finish_reason"
                raise provider.JudgeError(code, retryable=True)
            score, _ = parse_result(choice["message"]["content"], messages == recovery_messages)
            return result, score, provider.validate_score(score)
        except (ValueError, KeyError, IndexError, TypeError):
            raise provider.JudgeError("unparseable_provider_score", retryable=True) from None
    return request
