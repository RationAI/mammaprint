"""Check model-specific Hugging Face access without displaying credentials."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess

from huggingface_hub import HfApi, get_token


def _token(args: argparse.Namespace) -> str:
    if args.secret_name:
        # Capture the response in memory; never log the Secret or decoded token.
        raw = subprocess.check_output(
            [
                "kubectl",
                "--context",
                args.context,
                "--namespace",
                args.namespace,
                "get",
                "secret",
                args.secret_name,
                "-o",
                "json",
            ],
            stderr=subprocess.PIPE,
        )
        token = (
            base64.b64decode(json.loads(raw)["data"][args.secret_key]).decode().strip()
        )
    else:
        token = get_token()
    if not token:
        raise ValueError("No Hugging Face credential is available")
    return token


def check_access(token: str, models: list[str]) -> dict:
    api = HfApi(endpoint="https://huggingface.co", token=token)
    try:
        identity = api.whoami()
    except Exception as exc:
        return {
            "credential_valid": False,
            "error_type": type(exc).__name__,
            "http_status": getattr(getattr(exc, "response", None), "status_code", None),
            "models": [],
        }
    report = {
        "credential_valid": True,
        "account": identity.get("name"),
        "token_role": identity.get("auth", {}).get("accessToken", {}).get("role"),
        "models": [],
    }
    for model in models:
        result = {"model": model, "authorized": True}
        try:
            api.auth_check(repo_id=model, repo_type="model")
        except Exception as exc:
            result.update(
                authorized=False,
                error_type=type(exc).__name__,
                http_status=getattr(
                    getattr(exc, "response", None), "status_code", None
                ),
            )
        report["models"].append(result)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--context")
    parser.add_argument("--namespace")
    parser.add_argument(
        "--secret-name",
        help="Read this cluster credential only when explicitly authorized",
    )
    parser.add_argument("--secret-key", default="token")
    args = parser.parse_args(argv)
    if args.secret_name and not (args.context and args.namespace):
        parser.error("Cluster credentials require explicit --context and --namespace")
    if not args.secret_name and (args.context or args.namespace):
        parser.error(
            "Supply --secret-name for a cluster credential, or omit cluster options"
        )
    try:
        token = _token(args)
    except Exception as exc:
        # Avoid echoing exceptions that might include authentication material.
        print(
            json.dumps({"credential_loaded": False, "error_type": type(exc).__name__})
        )
        return 1
    report = check_access(token, args.models)
    print(json.dumps(report, indent=2))
    return int(
        not report["credential_valid"]
        or any(not item["authorized"] for item in report["models"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
