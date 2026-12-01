#!/usr/bin/env python3
"""Verify the configured GPT-4o route with one harmless JSON completion, without retries."""

import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


def validate_response(response: dict) -> dict:
    model = response.get("model")
    if not isinstance(model, str) or re.fullmatch(r"gpt-4o(?:-\d{4}-\d{2}-\d{2})?", model) is None:
        raise ValueError("The endpoint did not report GPT-4o or a dated GPT-4o snapshot.")
    choices = response.get("choices")
    if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
            or choices[0].get("finish_reason") != "stop"):
        raise ValueError("The route check did not produce one complete response.")
    content = json.loads(choices[0]["message"]["content"])
    if content != {"route_check": "ok"}:
        raise ValueError("The route check returned unexpected JSON.")
    return {"reported_model": model, "response_id": response.get("id"),
            "system_fingerprint": response.get("system_fingerprint"),
            "usage": response.get("usage"), "probe_response": content,
            "snapshot_to_pin": None if model == "gpt-4o" else model}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evaluation/judge.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-key", action="store_true", help="If the key is absent from the environment, enter it privately.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if (config.get("provider") != "openai" or config.get("base_url") != "https://api.openai.com/v1"
            or not isinstance(config.get("model"), str)
            or re.fullmatch(r"gpt-4o(?:-\d{4}-\d{2}-\d{2})?", config["model"]) is None):
        parser.error("Expected the explicit official OpenAI GPT-4o route; no alternative route or model is tried.")
    key = os.environ.get(config["api_key_env"])
    if not key and args.prompt_key:
        key = getpass.getpass(f"{config['api_key_env']} (hidden): ").strip()
    report: dict = {"passed": False, "checked_at": datetime.now(timezone.utc).isoformat(),
                    "endpoint": config["base_url"] + "/chat/completions", "requested_model": config["model"],
                    "api_key_present": bool(key), "automatic_retries": 0,
                    "scope": "Route and JSON-output smoke test; does not validate the scoring rubric or judge accuracy."}
    started = perf_counter()
    if not key:
        report["error_type"] = "MissingCredential"
        report["message"] = f"Set {config['api_key_env']} privately in the terminal running this command."
    else:
        payload = {"model": config["model"], "messages": [{"role": "user", "content":
                   'Return exactly this JSON object: {"route_check":"ok"}'}],
                   "temperature": config["temperature"], "response_format": {"type": "json_object"},
                   "max_completion_tokens": config["probe_max_completion_tokens"], "store": False}
        request = Request(report["endpoint"], data=json.dumps(payload).encode(), method="POST",
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=20) as result:
                report["http_status"] = result.status
                report["request_id"] = result.headers.get("x-request-id")
                response = json.load(result)
            if not isinstance(response, dict):
                raise ValueError("Expected a JSON response object.")
            report.update(validate_response(response))
            if config["model"] != "gpt-4o" and report["reported_model"] != config["model"]:
                raise ValueError("The endpoint reported a different snapshot from the pinned judge model.")
            report["passed"] = True
        except HTTPError as exc:
            report.update(error_type="HTTPError", http_status=exc.code)
            try:
                error = json.load(exc).get("error", {})
                if isinstance(error, dict):
                    report["api_error_code"] = error.get("code")
                    report["api_error_type"] = error.get("type")
            except (ValueError, AttributeError):
                pass
            # Do not persist response headers, request headers, URLs from errors,
            # or the error message, which could contain credential material.
        except (URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            report.update(error_type=type(exc).__name__, network_error_type=type(reason).__name__,
                          message="Could not reach the configured API endpoint; the model route is unverified.")
        except (KeyError, TypeError, ValueError) as exc:
            report.update(error_type=type(exc).__name__, message="The API response failed route or JSON validation.")
    report["elapsed_seconds"] = round(perf_counter() - started, 3)
    # Never print or save the credential, even if a malformed server response
    # contains it in a field normally considered safe.
    text = json.dumps(report, indent=2)
    if key:
        text = text.replace(key, "[REDACTED]")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent,
                                     prefix=f".{args.output.name}.", delete=False) as stream:
        stream.write(text + "\n")
    Path(stream.name).replace(args.output)
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
