"""Manual-only conditional S3 preflight. Never run with a real alert identity."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sys

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

BUCKET = "stock-intel-data-prod"
PREFIX = "data/_alerts/delivery_attempts_4h/stocks_eod/combo_signal/"
INITIAL = b'{"kind":"stocks-eod-permission-preflight","stage":1}\n'
UPDATED = b'{"kind":"stocks-eod-permission-preflight","stage":2}\n'
STALE = b'{"kind":"stocks-eod-permission-preflight","stage":"stale"}\n'
GATES = ("principal", "missing_read", "conditional_create", "created_read",
         "conditional_update", "updated_read", "stale_rejected", "unchanged_after_stale")


def error_category(exc: Exception) -> str:
    """Only return fixed categories; never print AWS exception text or metadata."""
    if isinstance(exc, ClientError):
        code = str(exc.response.get("Error", {}).get("Code", ""))
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {"NoSuchKey", "NotFound", "404"}:
            return "NOT_FOUND"
        if code in {"PreconditionFailed", "412"} or status == 412:
            return "PRECONDITION_FAILED"
        if code in {"ConditionalRequestConflict", "409"} or status == 409:
            return "CONDITIONAL_CONFLICT"
        if code in {"KMS.AccessDeniedException", "KMSAccessDeniedException", "KMS.DisabledException",
                    "KMS.InvalidStateException", "KMS.NotFoundException"}:
            return "KMS_ERROR"
        if code in {"AccessDenied", "AccessDeniedException", "403"} or status == 403:
            return "ACCESS_DENIED"
        return "AWS_ERROR"
    return "CLIENT_ERROR"


def run(sts, s3, key: str) -> dict:
    result = {"test_key": key, "gates": {name: {"result": "SKIP"} for name in GATES},
              "encryption": "UNKNOWN"}
    gates = result["gates"]
    def record(name: str, passed: bool, category: str | None = None) -> None:
        gates[name] = {"result": "PASS" if passed else "FAIL"}
        if category:
            gates[name]["category"] = category
    def get():
        return s3.get_object(Bucket=BUCKET, Key=key)
    def encryption(response):
        algorithm = response.get("ServerSideEncryption")
        result["encryption"] = algorithm if algorithm in {"AES256", "aws:kms", "aws:kms:dsse"} else "OTHER_OR_UNREPORTED"
    try:
        principal = sts.get_caller_identity()
        arn = principal.get("Arn")
        if not isinstance(arn, str) or not arn:
            record("principal", False, "INVALID_RESPONSE")
            return result
        result["principal_arn_sha256"] = hashlib.sha256(arn.encode()).hexdigest()
        record("principal", True)
    except Exception as exc:
        record("principal", False, error_category(exc))
        return result
    try:
        response = get()
        response["Body"].close()
        record("missing_read", False, "OBJECT_ALREADY_EXISTS")
        return result
    except Exception as exc:
        category = error_category(exc)
        # Match core.storage's missing-object handling, not HTTP 404 alone.
        record("missing_read", category == "NOT_FOUND", category)
        if category != "NOT_FOUND":
            return result
    try:
        response = s3.put_object(Bucket=BUCKET, Key=key, Body=INITIAL,
                                 ContentType="application/json", IfNoneMatch="*")
        record("conditional_create", True)
        encryption(response)
    except Exception as exc:
        record("conditional_create", False, error_category(exc))
        return result
    try:
        response = get()
        first_data, first_etag = response["Body"].read(), response.get("ETag")
        encryption(response)
        valid = first_data == INITIAL and isinstance(first_etag, str) and bool(first_etag)
        record("created_read", valid, None if valid else "INTEGRITY_OR_ETAG")
        if not valid:
            return result
    except Exception as exc:
        record("created_read", False, error_category(exc))
        return result
    try:
        s3.put_object(Bucket=BUCKET, Key=key, Body=UPDATED,
                      ContentType="application/json", IfMatch=first_etag)
        record("conditional_update", True)
    except Exception as exc:
        record("conditional_update", False, error_category(exc))
        return result
    try:
        response = get()
        data, updated_etag = response["Body"].read(), response.get("ETag")
        encryption(response)
        valid = data == UPDATED and isinstance(updated_etag, str) and bool(updated_etag) and updated_etag != first_etag
        record("updated_read", valid, None if valid else "INTEGRITY_OR_ETAG")
        if not valid:
            return result
    except Exception as exc:
        record("updated_read", False, error_category(exc))
        return result
    try:
        s3.put_object(Bucket=BUCKET, Key=key, Body=STALE,
                      ContentType="application/json", IfMatch=first_etag)
        record("stale_rejected", False, "STALE_WRITE_ACCEPTED")
    except Exception as exc:
        category = error_category(exc)
        record("stale_rejected", category == "PRECONDITION_FAILED", category)
    try:
        response = get()
        valid = response["Body"].read() == UPDATED and response.get("ETag") == updated_etag
        encryption(response)
        record("unchanged_after_stale", valid, None if valid else "OBJECT_CHANGED")
    except Exception as exc:
        record("unchanged_after_stale", False, error_category(exc))
    return result


def main() -> int:
    # Never fall back to instance credentials or another configured profile.
    if not os.getenv("AWS_ACCESS_KEY_ID") or not os.getenv("AWS_SECRET_ACCESS_KEY"):
        print(json.dumps({"result": "FAIL", "category": "MISSING_CONFIGURED_CREDENTIALS"}))
        return 1
    key = PREFIX + hashlib.sha256(b"stocks-eod-permission-preflight:" + secrets.token_bytes(32)).hexdigest() + ".json"
    print(json.dumps({"test_key": key, "purpose": "stocks-eod-permission-preflight", "cleanup": "not performed"}), flush=True)
    try:
        config = Config(retries={"total_max_attempts": 1, "mode": "standard"}, connect_timeout=5, read_timeout=20)
        sts = boto3.client("sts", region_name="us-east-1", config=config)
        s3 = boto3.client("s3", region_name="us-east-1", config=config)
        result = run(sts, s3, key)
    except Exception:
        print(json.dumps({"result": "FAIL", "category": "CLIENT_SETUP_ERROR", "test_key": key}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0 if all(gate["result"] == "PASS" for gate in result["gates"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
