# Weekly options-universe publication and recovery

The existing contract publishes four Git reference files together:
`ref/nasdaqlisted.txt`, `ref/otherlisted.txt`, `ref/options_eligible.csv`, and
`ref/symbol_to_etf_options_eligible.csv`. The first two are cached candidate
sources and may be fallback copies; the latter two are the generated universe
and ETF mapping. The mapping QA email remains best-effort and is not a required
publication destination. No production S3 data is a new output. The execution
registry is operational state, not a reference-file publication destination.

After the existing guard and validation, a successful build creates a local
receipt only if both universe and mapping were written. It captures all four
files and a manifest with the checkout SHA, run ID/attempt, generation time,
file SHA-256 hashes, byte sizes, CSV/pipe row counts (excluding header), source
input-tree identity, threshold configuration, and pandas/NumPy/yfinance
versions. GitHub Actions uploads this candidate as
`weekly-options-candidate-<run-id>-<attempt>` before any Git push. Retention is
14 days; automatic publication and recovery accept candidates at most seven
days old. Generation, artifact upload and publication are separate outcomes:
`BUILT_UNPUBLISHED` is not final success. Non-main dispatches do not build or
mark production state.

The publisher verifies the run's workflow, repository, event, branch, SHA,
attempt, successful build/upload steps, age, manifest and file integrity. It
checks all accessible acquisition history, including every attempt of later reruns, for a newer
or ambiguous generation. A later successful guard skip is accepted only when
its workflow and guard source match; unknown history fails closed. It then
fetches current `main`, requires that the generation inputs match the checkout
and that the checkout remains an ancestor, and compares **all four** target
file hashes. If the target tuple still matches the checkout, it makes a commit
on the fetched tip and pushes normally; unrelated concurrent changes are
retained. A rejected or uncertain push is retried at most three times after a
fresh fetch. If all four current files already equal the artifact, publication
is idempotently accepted. Any other target-file difference is a conflict and
requires review. There is no force-push or automatic conflict resolution.

The scheduled build and manual recovery use the same repository-wide
`options-universe` concurrency group with `cancel-in-progress: false`. This
serializes running group members but does not block unrelated PR merges.
GitHub may replace an older *pending* run when a newer run enters the same
group; the stored candidate survives for its retention period. Before new
acquisition, a fail-closed check blocks any successfully uploaded candidate
whose publication failed or was interrupted, unless a successful trusted
recovery for that exact source run, attempt and artifact ID is recorded. The
check does not age unresolved candidates out: if the artifact or its metadata
has expired, review and a separately authorized remediation are required.
The check scans historical attempts, so unavailable GitHub history or API
limits can stop acquisition until the evidence is restored or reviewed. The check does not
start a second acquisition workflow or add a schedule. Queued same-group runs
have not acquired and do not block the currently running member.

## Publication-only recovery

After reviewing a failed/unfinished source run and separately authorizing
recovery, open Actions → **Recover Weekly Options Publication**, choose `main`,
and supply the original weekly build's run ID, attempt number, and immutable
artifact ID from the upload step or the run artifacts API. The full tuple
identifies the retained artifact; a later rerun does not replace its identity. It downloads
that run's named artifact and verifies the requested identity before invoking
the same publisher. It performs no universe acquisition, provider calls, mapping
rebuild or QA email. An untrusted/missing artifact, wrong source or attempt,
changed inputs, newer/ambiguous acquisition, conflicting reference change,
expired/stale candidate or unavailable GitHub verification fails closed. Do
not edit the manifest or force-push. Preserve the original artifact and logs for
review; do not repurpose another run's artifact. A recovery on a non-main ref
is skipped and cannot mark production state.

The artifact is a GitHub Actions artifact, not a cryptographically signed
external ledger: trust depends on the repository's Actions access, retained
artifact integrity and GitHub API history. Recovery requires `contents: write`
and `actions: read` for the workflow token and the existing production registry
credentials. History/API access failures and runs that cannot be ordered are
intentional hard stops. A candidate older than seven days cannot be recovered;
if no valid candidate remains, obtain authorization for a fresh generation.
The December 27 failed run predates artifact capture and did not upload one;
this change cannot recover those lost bytes.

## Registry and failure windows

After a confirmed fast-forward push, or an exact already-published match, the
publisher conditionally creates or updates the independent object
`data/_runs/weekly_options_publication_receipt.json`. The receipt records the
run, attempt, immutable artifact ID, generation time, published commit and four
file hashes. It never relies on a shared parquet read/modify/write. A bounded
ETag conditional update refuses older or conflicting generations. The prebuild
guard groups publications into New York Sunday-through-Saturday calendar weeks,
based on the source build step's verified start timestamp, and skips acquisition
for the same week only after confirming that the recorded commit is an ancestor
of current main and all four current files match. A delayed build that started
in an earlier week cannot suppress the next week's refresh. A previous-week
receipt allows normal acquisition; the existing registry guard and Sunday
schedule still apply. A confirmed absent receipt allows bootstrap. A malformed,
inaccessible or conflicting current-week receipt fails closed.

The normal manual dispatch also respects this weekly guard. To request a new
same-week acquisition deliberately, an operator may set `force_refresh: true`
on the manual weekly workflow. This does not bypass pending-candidate, receipt
integrity, publication-conflict or registry-success checks. A scheduled run
cannot use this override. A stale shared-registry overwrite alone cannot trigger
another acquisition for the already published weekly cycle.

Only after the receipt is durable does the publisher update the weekly registry
timestamp to the candidate generation time. A local weekly-only bounded compare-and-swap
preserves concurrent registry changes observed before its write and refuses to
replace a later weekly timestamp. It requires conditional S3 `GetObject` and
`PutObject` permissions on the **registry object**; the prior EOD preflight only
exercised the EOD attempt prefix and does not prove these permissions.

Other jobs still update the shared registry parquet with unconditional
read/modify/write. A stale non-cooperating writer can overwrite a successful CAS
*afterward*; fully eliminating that race requires a separately reviewed
cross-workflow registry change. GitHub and S3 cannot be updated atomically: a
crash or marker failure after push leaves published files with an unconfirmed
registry mark. Recover using the same artifact: the exact-target check avoids a
duplicate commit before retrying the marker. A crash before artifact upload has
no recoverable bundle. A generated artifact may be retained but no newer output
can be proven safe if Actions history is unavailable or incomplete. Direct
human Git pushes outside the group can still race after a check; compare and
push are fail-closed, but a later independent update can always supersede a
successful publication. Do not manually reset registry state or bypass checks.

## IAM prerequisite and read-only investigation

The existing weekly AWS principal needs the following, subject to effective
identity policies, bucket policies, permission boundaries, SCPs and KMS policy:

- `s3:GetObject` (also authorizes object HEAD) and conditional `s3:PutObject` on
  `arn:aws:s3:::stock-intel-data-prod/data/_runs/execution_registry.parquet`.
- `s3:GetObject` and conditional `s3:PutObject` on
  `arn:aws:s3:::stock-intel-data-prod/data/_runs/weekly_options_publication_receipt.json`.
- Missing-object detection may require `s3:ListBucket` on
  `arn:aws:s3:::stock-intel-data-prod`, restricted as appropriate to the exact
  relevant keys/prefix. Without effective bucket listing, a missing object can
  return 403 instead of 404; the conditional storage code fails closed on 403.
  The existing registry guard also uses s3fs existence checks and parquet reads,
  whose effective HEAD/list/read permissions must be reviewed.
- If SSE-KMS applies, effective `kms:Decrypt` for reads and
  `kms:GenerateDataKey` for writes are required on the actual configured key;
  key policy, grants, encryption context, bucket keys and any additional KMS
  conditions must also permit the operation. No SSE-KMS configuration is assumed.

For each object, the protocol is `GetObject` (bytes plus ETag), then
`PutObject` with `If-Match` set to that exact ETag. Creation when absent uses
`If-None-Match: *`; 409/412 causes bounded re-read/retry, not an unconditional
write. No delete operation is needed. The receipt is a separate key; the registry
remains shared with older unconditional writers. The prior EOD attempt-prefix
preflight did not test these object ARNs or their conditions.

Before rollout, an administrator should inspect effective identity, bucket and
KMS policies and determine whether missing-object detection and both conditional
operations are allowed. If a live protocol test remains necessary, seek
separate authorization for a manual-only preflight using a single unique test
key such as `data/_runs/preflight_weekly_publication/<random-id>`, with read,
conditional create, read, conditional update,
stale-ETag rejection and integrity verification. Do not touch either live key,
do not delete the test object without separate authorization, and recognize that
a test-key success does not prove object-specific policy conditions.

A push followed by receipt failure leaves the candidate pending and blocks new
acquisition. Recover the same artifact to match the already-published files and
write the receipt; then the registry mark is attempted. If registry marking fails
after receipt persistence, the same recovery is idempotent. If the artifact or
Actions history is unavailable, or the target files or source change, recovery
fails closed and requires review. A crash before artifact upload cannot be
recovered. A stale non-cooperating shared-registry writer can still erase the
weekly marker, but the independent receipt continues to protect against
reacquisition in its publication week while it matches main. It does not repair
other workflows' registry rows; the next New York Sunday starts a new cycle.
