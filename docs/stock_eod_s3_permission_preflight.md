# Temporary Stock EOD conditional S3 permission preflight

The manual-only workflow tests the protocol used for EOD notification attempt
records with the same `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` secrets
as Stocks Daily EOD. It has GitHub `contents: read` permission and does not
need an OIDC token, Telegram credentials, registry access or ingestion.

Each invocation generates a random SHA-256-shaped `<digest>.json` key under
`data/_alerts/delivery_attempts_4h/stocks_eod/combo_signal/` in
`stock-intel-data-prod`. The digest is generated from an explicitly tagged
preflight nonce, not a notification identity. The workflow prints the full key
and writes fixed JSON labeled `stocks-eod-permission-preflight`. Preserve the
key from the first log line even if later gates fail: a timed-out PUT can have
succeeded. It never deletes the object. It stops before any write if the initial
GET does not establish the object is missing. Creation uses `If-None-Match: *`,
so even a collision or race cannot overwrite an existing key. There are no
automatic client retries.

After this workflow is available on the default branch, an authorized operator
may use Actions → **Temporary Stock EOD S3 permission preflight** → **Run
workflow**, selecting the reviewed workflow revision. GitHub requires a
`workflow_dispatch` workflow to exist on the default branch before it can be
dispatched. This PR does not authorize merging or dispatching it. The job reports
each gate as PASS, FAIL, or SKIP and exits nonzero unless every gate passes.
The STS identity is reported only as an SHA-256 fingerprint of the principal
ARN. Logs contain no credential values, ARN, response bodies, signal data, or
chat IDs.

`ACCESS_DENIED` alone does not establish whether IAM, bucket policy, KMS key
policy, or missing `ListBucket` permission caused the failure. An explicit KMS
error is categorized as `KMS_ERROR`. The reported encryption algorithm is
observed metadata; a successful protocol verifies only the exercised request
and key, not all policy configurations. Investigate a denial through authorized
AWS policy/CloudTrail review without printing credentials or raw responses.

For cleanup, record the exact printed test key and confirm that the object is
this run's `stocks-eod-permission-preflight` JSON. Seek separate authorization
before deleting that single object or any versions. Do not delete an entire
prefix. Object versioning or retention may require additional review; deletion
is not part of the workflow. Disable or remove this temporary workflow after
its purpose is complete, under normal repository change controls.
