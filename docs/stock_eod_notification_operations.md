# Stock EOD notification operations

The data registry is marked after data and health succeed and before notifications.
Each EOD message part has an attempt object under
`data/_alerts/delivery_attempts_4h/stocks_eod/combo_signal/` (the shared path
is retained for compatibility). The runner needs `s3:GetObject` and
`s3:PutObject` for that prefix, including conditional `If-None-Match` creation
and `If-Match` updates. A missing object can return 403 instead of 404 if the
caller lacks effective `s3:ListBucket` permission; do not assume a condition on
`s3:prefix` is effective in the actual GetObject authorization context.

[Production preflight run 51953342264](https://github.com/chineduezebuiroh/stock-market-intel/actions/runs/51953342264)
passed the missing read, conditional create/update, stale ETag rejection and
read-back gates at commit `6697dda22ed9cb10871054017a6501e9c430aecc` using
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, the same secret names used by
Stocks Daily EOD. It exercised one key in this bucket and prefix with `AES256`
(SSE-S3), not SSE-KMS. It does not establish SSE-KMS permissions or protect
against later credential, bucket policy, KMS policy or encryption changes.
SSE-KMS can require `kms:Decrypt` and `kms:GenerateDataKey` as applicable.
The preflight object was intentionally retained; do not remove it without
separate authorization.


`INTENT_RECORDED` proves no POST was started by the protocol. `POST_STARTED`
may represent a crash before or after the POST. `HTTP_REJECTED` is a definite
4xx response; `DELIVERY_UNCONFIRMED` is ambiguous. `CONFIRMED` contains the
Telegram message ID. Attempt records are never automatically retried or
cleared for EOD. Review their state and reconcile manually before any retry;
confirmed earlier parts must not be resent. A failed confirmation write leaves
`POST_STARTED`, even if Telegram accepted the message. A crash after data
publication but before the registry mark remains a separate recovery window.

The aggregate disposition reports newly sent, previously confirmed, rejected,
uncertain, confirmed-but-record-uncertain and not-attempted parts. A category
of `FingerprintStoreFailed` means all parts were confirmed but the legacy
fingerprint could not be saved. Review the workflow log or step summary for
partial delivery rather than rerunning ingestion.

EOD part identity includes the exact formatted part and resolved destination,
along with its existing combo, date, fingerprint and position. Only a digest is
stored in the attempt record and object name; neither the message nor chat ID
is stored there. A repeated identical part is suppressed after confirmation or
uncertain delivery. A changed payload or destination is a distinct attempt:
if an earlier delivery is uncertain, that distinct attempt may overlap signals
already received and needs operational judgment. Identity digests are not a
substitute for S3 access controls. This changes the attempt identity version;
records made by the pre-deployment draft cannot suppress the new identities.


## Release and recovery checks

Before a release, verify CI on the final head and on the current main integration,
and arrange monitoring for both `[NOTIFICATION_DISPOSITION]` and
`[NOTIFICATION_WARNING]` even when the job succeeds. After a separately
approved deployment, observe the next normal scheduled run rather than forcing
a manual ingestion. Check family publication, coverage and combo health, the
registry mark, both combo dispositions, and each expected part. An absent
notification can be legitimate when no signals exist; reconcile it with the
combo health and signal count. Do not print signal content or chat IDs.

## Reconcile one notification part (read-only)

1. In the run log, locate `[NOTIFICATION_PART]` or `part_details` in
   `[NOTIFICATION_DISPOSITION]` for the affected combo and part. Record the
   `identity_digest`, `part_index`, `part_total`, `outcome`, `intent` and
   `attempt_id` when present. Correlation events are flushed before intent
   creation and before the POST. The 64-hex digest is the object basename; it
   is not a message or chat ID. Treat logs and digests as access-controlled.
2. From an authorized, read-only environment with the repository and Python
   dependencies installed, inspect exactly that record (replace the placeholder
   with the digest from the log; do not paste payload or destination):

   ```sh
   python -m diagnostics.inspect_stock_eod_attempt <64-lowercase-hex-digest>
   ```

   The script does one `GetObject` for the fixed production bucket and EOD
   attempt prefix; it performs no write, listing or Telegram call. It prints
   allowlisted state, attempt ID, timestamps, HTTP status and message ID when
   present. `NOT_FOUND` and access errors do not establish that retry is safe,
   including after uncertain S3 writes: a prior POST, concurrent writer, later
   deletion, or an ambiguous write can make the delivery history uncertain.
   Do not automatically retry, reset or infer non-delivery from `NOT_FOUND`.
   Escalate and repeat the read only under the operator's read-only access policy. Compare
   the record attempt ID to the log. An ID from `INTENT_CREATE_STARTED` is a
   candidate until `intent` is `PRESENT`; a timeout or conditional conflict may
   leave the actual record owned by another attempt. If IDs differ, stop and
   investigate the other writer. For a pre-identity formatting/configuration
   failure, a digest may be null because no attempt record was addressed.
3. Inspect only already-available authorized Telegram evidence for that part
   and time. Do not send a test message. `CONFIRMED` means do not retry;
   `POST_STARTED` or `DELIVERY_UNCONFIRMED` means delivery is uncertain—do not
   retry or reset based on absence of visible evidence. `HTTP_REJECTED` means
   the recorded request was rejected; `INTENT_RECORDED` means this protocol
   did not start its POST. Even for these states, check ownership and concurrent
   activity and seek separately authorized, reviewed recovery before any retry.
   A `POST_STARTED` record can remain after Telegram confirmed delivery if the
   confirmation write failed; use the part log and available Telegram evidence
   to distinguish this case. If evidence is missing or conflicts, escalate and
   leave the record unchanged.
4. Preserve the log, record digest, matching attempt ID, observed state and
   decision. Do not print message text, raw destination or credentials. This
   procedure does not reset records or replay messages. Exactly-once delivery
   is not guaranteed: changed payloads or destinations are new identities, and
   a crash after registry success but before notifications can leave them
   unattempted.

If the rollout needs to be reversed, use the normal separately authorized code
rollback process. A rollback to prior code can restore notification-coupled
registry failure and does not preserve the new attempt-based duplicate
suppression; do not rerun ingestion or send notifications blindly. The temporary
preflight workflow can be removed in a separately reviewed change after the
permission evidence has been retained. Deleting its test object or versions
requires separate authorization.
