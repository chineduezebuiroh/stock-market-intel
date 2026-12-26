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

There is currently no EOD log field linking a disposition to an individual
attempt object: the EOD disposition reports aggregate counts and category but
not part number, identity digest or attempt ID. The attempt record does not
contain the original payload or destination. Locating a particular unresolved
part therefore requires reproducing the exact original data, formatting,
recipient and part ordering; a later overwritten snapshot or changed settings
may prevent that reconstruction. Do not guess which object to alter, clear an
uncertain record, or resend an uncertain part. Escalate for operator
reconciliation. Establish a reviewed, safe correlation and reconciliation
procedure before relying on automated recovery. Exactly-once delivery is not
guaranteed: a changed payload/destination is a new identity, and a crash after
registry success but before notifications can leave them unattempted.

If the rollout needs to be reversed, use the normal separately authorized code
rollback process. A rollback to prior code can restore notification-coupled
registry failure and does not preserve the new attempt-based duplicate
suppression; do not rerun ingestion or send notifications blindly. The temporary
preflight workflow can be removed in a separately reviewed change after the
permission evidence has been retained. Deleting its test object or versions
requires separate authorization.
