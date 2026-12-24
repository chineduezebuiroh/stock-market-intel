# Stock EOD notification operations

The data registry is marked after data and health succeed and before notifications.
Each EOD message part has an attempt object under
`data/_alerts/delivery_attempts_4h/stocks_eod/combo_signal/` (the shared path
is retained for compatibility). The runner needs `s3:GetObject` and
`s3:PutObject` for that prefix, including conditional `If-None-Match` creation
and `If-Match` updates. A missing object can return 403 instead of 404 unless
`s3:ListBucket` is granted with an appropriate prefix restriction. Verify the
actual principal, bucket policy, encryption and KMS key policy: SSE-KMS can
also require `kms:Decrypt` on reads and `kms:GenerateDataKey` on writes. These
permissions have not been verified against production by this change.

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
