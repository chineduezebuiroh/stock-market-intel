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

The preflight's initial GET and PR #64's `core.storage.read_bytes_with_revision`
use the same missing-object rule: only S3 error codes `NoSuchKey`, `NotFound`,
or `404` are treated as missing. An `AccessDenied`/403 response is not treated
as a missing object. When the key does not exist, S3 generally returns 404 if
the caller has effective `s3:ListBucket` permission on the bucket and 403 if it
does not. Therefore a principal that can GET existing objects and conditionally
PUT but cannot receive a missing-object 404 cannot use the new-attempt path:
the preflight stops before writing, and the production sender reports an attempt
store failure and does not post the notification. A 403 is not proof that the
key is absent or that `ListBucket` is the sole missing permission.

The operator must verify effective `s3:ListBucket` permission for the bucket in
the actual GET authorization context, together with the required object and
applicable KMS permissions. A policy conditioned on `s3:prefix` should not be
assumed sufficient merely because it permits a `ListBucket` request: condition
keys available for an object GET authorization must also match. Confirm the
actual missing-object response with this preflight and review IAM, bucket and
KMS policies rather than broadening access automatically. See the AWS
[GetObject permissions documentation](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html).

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
