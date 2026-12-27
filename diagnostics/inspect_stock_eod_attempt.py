"""Read exactly one EOD attempt record by digest; never mutate or send."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import re

import boto3
from botocore.exceptions import ClientError

BUCKET = "stock-intel-data-prod"
PREFIX = "data/_alerts/delivery_attempts_4h/stocks_eod/combo_signal/"
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
ATTEMPT = re.compile(r"[0-9a-f]{32}\Z")
STATES = {"INTENT_RECORDED", "POST_STARTED", "CONFIRMED", "HTTP_REJECTED", "DELIVERY_UNCONFIRMED"}
GUIDANCE = {"INTENT_RECORDED": "NO_POST_STARTED_REVIEW_BEFORE_RETRY",
            "POST_STARTED": "UNCERTAIN_DO_NOT_RETRY",
            "DELIVERY_UNCONFIRMED": "UNCERTAIN_DO_NOT_RETRY",
            "HTTP_REJECTED": "REJECTED_REVIEW_BEFORE_RETRY",
            "CONFIRMED": "CONFIRMED_DO_NOT_RETRY"}


def inspect(s3, digest: str) -> dict:
    if not DIGEST.fullmatch(digest):
        return {"result": "INVALID_DIGEST"}
    try:
        response = s3.get_object(Bucket=BUCKET, Key=PREFIX + digest + ".json")
        raw = response["Body"].read(16385)
        if len(raw) > 16384:
            return {"result": "INVALID_RECORD", "identity_digest": digest}
        record = json.loads(raw)
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        category = "NOT_FOUND" if code in {"NoSuchKey", "NotFound", "404"} else "ACCESS_OR_READ_ERROR"
        return {"result": category, "identity_digest": digest, "guidance": "UNKNOWN_DO_NOT_RETRY"}
    except Exception:
        return {"result": "READ_OR_PARSE_ERROR", "identity_digest": digest}
    try:
        attempt = record["attempt_id"]
        state = record["state"]
        if (record["schema"] != 1 or record["job"] != "stocks_eod" or
                record["notification_type"] != "combo_signal" or record["identity_digest"] != digest or
                not isinstance(attempt, str) or not ATTEMPT.fullmatch(attempt) or state not in STATES):
            raise ValueError()
        result = {"result": "FOUND", "identity_digest": digest, "attempt_id": attempt,
                  "state": state, "guidance": GUIDANCE[state]}
        for field in ("created_at", "updated_at"):
            value = record[field]
            if not isinstance(value, str) or len(value) > 40:
                raise ValueError()
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            result[field] = value
        for field in ("http_status", "message_id"):
            value = record.get(field)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError()
                result[field] = value
        return result
    except (KeyError, TypeError, ValueError):
        return {"result": "INVALID_RECORD", "identity_digest": digest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("digest", help="64 lowercase hexadecimal digits from NOTIFICATION_PART")
    args = parser.parse_args()
    if not DIGEST.fullmatch(args.digest):
        result = {"result": "INVALID_DIGEST"}
    else:
        try:
            result = inspect(boto3.client("s3", region_name="us-east-1"), args.digest)
        except Exception:
            result = {"result": "CLIENT_SETUP_ERROR", "identity_digest": args.digest}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["result"] == "FOUND" else 1


if __name__ == "__main__":
    raise SystemExit(main())
