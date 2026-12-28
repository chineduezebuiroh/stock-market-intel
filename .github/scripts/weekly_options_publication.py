"""Build, validate and fast-forward-publish a weekly options artifact."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TARGETS = ("ref/nasdaqlisted.txt", "ref/otherlisted.txt", "ref/options_eligible.csv", "ref/symbol_to_etf_options_eligible.csv")
INPUTS = ("jobs/run_build_options_universe.py", ".github/scripts/run_weekly_build_options_universe.py",
          ".github/scripts/weekly_options_publication.py", ".github/workflows/weekly_build_options_universe.yml",
          "core/paths.py", "core/qa_etf.py", "etl/etf_matching.py", "etf", "config", "requirements.txt")
WORKFLOW = ".github/workflows/weekly_build_options_universe.yml"
STEP_BUILD = "Build weekly options candidate"
LEGACY_STEP_BUILD = "Run weekly options-universe rebuild (DST-aware, NY time)"
STEP_UPLOAD = "Upload generated candidate"
STEP_PUBLISH = "Publish verified candidate and mark registry"
RECOVER_WORKFLOW = ".github/workflows/recover_weekly_options_publication.yml"
STEP_RECOVER = "Verify and publish without acquisition"
MAX_AGE = timedelta(days=7)
SHA = re.compile(r"[0-9a-f]{40}\Z")
HASH = re.compile(r"[0-9a-f]{64}\Z")
RUN = re.compile(r"[1-9][0-9]*\Z")


class PublicationError(RuntimeError):
    pass


def git(*args, cwd=None, check=True):
    result = subprocess.run(["git", *map(str, args)], cwd=cwd or ROOT, text=True, capture_output=True)
    if check and result.returncode:
        raise PublicationError("git operation failed: " + str(args[0]))
    return result


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(data, path):
    try:
        with_data = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), delimiter="|" if path.endswith(".txt") else ",")
        return max(0, sum(1 for _ in with_data) - 1)
    except (UnicodeError, csv.Error) as exc:
        raise PublicationError("invalid reference file: " + path) from exc


def tree_identity(sha):
    return digest(git("ls-tree", "-r", "--full-tree", sha, "--", *INPUTS).stdout.encode())


def capture(destination, run_id, attempt, now=None):
    if not RUN.fullmatch(run_id) or not RUN.fullmatch(attempt):
        raise PublicationError("invalid GitHub run identity")
    base = git("rev-parse", "HEAD").stdout.strip()
    if git("diff", "--quiet", "HEAD", "--", *INPUTS, check=False).returncode:
        raise PublicationError("generation inputs differ from checkout")
    if not SHA.fullmatch(base):
        raise PublicationError("invalid checkout SHA")
    destination.mkdir(parents=True, exist_ok=False)
    meta = {}
    for path in TARGETS:
        source = ROOT / path
        if not source.is_file() or source.is_symlink():
            raise PublicationError("missing reference file: " + path)
        data = source.read_bytes()
        if not data:
            raise PublicationError("empty reference file: " + path)
        output = destination / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
        meta[path] = {"sha256": digest(data), "rows": rows(data, path), "bytes": len(data)}
    now = now or datetime.now(timezone.utc)
    manifest = {"schema": 1, "checkout_sha": base, "run_id": run_id, "run_attempt": attempt,
                "generated_at": now.astimezone(timezone.utc).isoformat(),
                "input_tree_sha256": tree_identity(base),
                "validation_min_pct": os.getenv("OPTIONS_UNIVERSE_MIN_PCT_OF_PREV", "0.75"),
                "runtime": {p: importlib.metadata.version(p) for p in ("pandas", "numpy", "yfinance")},
                "files": meta}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def read_candidate(directory, now=None):
    try:
        if (directory.is_symlink() or (directory / "ref").is_symlink()
                or (directory / "manifest.json").is_symlink()):
            raise ValueError()
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["schema"] != 1 or not SHA.fullmatch(manifest["checkout_sha"]) or not HASH.fullmatch(manifest["input_tree_sha256"]):
            raise ValueError()
        if not RUN.fullmatch(manifest["run_id"]) or not RUN.fullmatch(manifest["run_attempt"]):
            raise ValueError()
        runtime = manifest["runtime"]
        if (not isinstance(runtime, dict) or set(runtime) != {"pandas", "numpy", "yfinance"}
                or not all(isinstance(x, str) and x for x in runtime.values())
                or not isinstance(manifest["validation_min_pct"], str)):
            raise ValueError()
        generated = datetime.fromisoformat(manifest["generated_at"])
        if generated.utcoffset() is None:
            raise ValueError()
        now = now or datetime.now(timezone.utc)
        if generated > now + timedelta(minutes=5) or now - generated > MAX_AGE:
            raise PublicationError("candidate is stale or future-dated")
        if set(manifest["files"]) != set(TARGETS):
            raise ValueError()
        for path in TARGETS:
            candidate = directory / path
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError()
            data = candidate.read_bytes()
            if not data or manifest["files"][path] != {"sha256": digest(data), "rows": rows(data, path), "bytes": len(data)}:
                raise ValueError()
        return manifest
    except PublicationError:
        raise
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise PublicationError("candidate missing, malformed or corrupt") from exc


def github_json(endpoint, token):
    url = "https://api.github.com/repos/" + os.environ["GITHUB_REPOSITORY"] + endpoint
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token,
        "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            return json.load(response)
    except Exception as exc:
        raise PublicationError("GitHub verification unavailable") from exc


def run_jobs(run_id, token):
    # An acquisition workflow has one job. Reject paginated/ambiguous responses.
    data = github_json(f"/actions/runs/{run_id}/jobs?per_page=100", token)
    if data.get("total_count") != 1 or len(data.get("jobs", [])) != 1:
        raise PublicationError("cannot verify acquisition job")
    return {step["name"]: step for step in data["jobs"][0].get("steps", [])}


def verify_source_and_supersession(manifest, *, token, current_run, recovery):
    source_id = manifest["run_id"]
    source = github_json(f"/actions/runs/{source_id}", token)
    if (str(source.get("id")) != source_id or source.get("path") != WORKFLOW
            or source.get("head_branch") != "main" or source.get("event") not in {"schedule", "workflow_dispatch"}
            or source.get("head_sha") != manifest["checkout_sha"]
            or str(source.get("run_attempt")) != manifest["run_attempt"]
            or source.get("repository", {}).get("full_name") != os.environ["GITHUB_REPOSITORY"]):
        raise PublicationError("candidate source run does not match manifest")
    if recovery and source.get("status") != "completed":
        raise PublicationError("source run has not completed")
    if not recovery and source_id != current_run:
        raise PublicationError("candidate does not belong to this run")
    steps = run_jobs(source_id, token)
    if steps.get(STEP_BUILD, {}).get("conclusion") != "success" or steps.get(STEP_UPLOAD, {}).get("conclusion") != "success":
        raise PublicationError("source did not upload a validated candidate")
    source_start = steps.get(STEP_BUILD, {}).get("started_at")
    if not source_start:
        raise PublicationError("source build start time unavailable")
    try:
        started = datetime.fromisoformat(source_start.replace("Z", "+00:00"))
        generated = datetime.fromisoformat(manifest["generated_at"])
        if generated < started - timedelta(minutes=5):
            raise PublicationError("candidate predates its source build")
        if source.get("status") == "completed":
            completed = datetime.fromisoformat(source["updated_at"].replace("Z", "+00:00"))
            if generated > completed + timedelta(minutes=5):
                raise PublicationError("candidate postdates its source run")
    except (KeyError, TypeError, ValueError) as exc:
        raise PublicationError("source timestamps unavailable") from exc
    # Scan every accessible acquisition run, including reruns whose created_at
    # precedes the source. Never assume a missing page or ambiguous job is safe.
    for page in range(1, 101):
        data = github_json(f"/actions/workflows/weekly_build_options_universe.yml/runs?per_page=100&page={page}", token)
        runs = data.get("workflow_runs")
        if not isinstance(runs, list):
            raise PublicationError("cannot verify newer acquisition runs")
        for run in runs:
            if str(run.get("id")) == source_id or run.get("head_branch") != "main":
                continue
            if run.get("event") not in {"schedule", "workflow_dispatch"}:
                continue
            if run.get("status") in {"queued", "waiting", "requested", "pending"}:
                # These runs cannot acquire while this group member is running.
                continue
            if run.get("status") != "completed":
                raise PublicationError("another acquisition is active or ambiguous")
            updated = run.get("updated_at")
            if not updated:
                raise PublicationError("cannot determine acquisition ordering")
            if updated < source_start:
                continue
            steps = run_jobs(str(run["id"]), token)
            build = steps.get(STEP_BUILD) or steps.get(LEGACY_STEP_BUILD, {})
            build_start = build.get("started_at")
            if not build_start:
                if build.get("conclusion") == "skipped":
                    continue
                raise PublicationError("cannot determine later build ordering")
            if build_start < source_start:
                continue
            # A successful guard step followed by an intentionally skipped
            # upload is the only later run proven not to have built a candidate.
            if (steps.get(STEP_BUILD, {}).get("conclusion") == "success"
                    and steps.get(STEP_UPLOAD, {}).get("conclusion") == "skipped"):
                # Only trust the skip semantics if its workflow/runner code is unchanged.
                later_sha = run.get("head_sha", "")
                if not SHA.fullmatch(later_sha) or git("diff", "--quiet", manifest["checkout_sha"], later_sha,
                        "--", WORKFLOW, ".github/scripts/run_weekly_build_options_universe.py", check=False).returncode:
                    raise PublicationError("newer skipped run has incompatible workflow")
                continue
            raise PublicationError("a newer acquisition may supersede this candidate")
        if len(runs) < 100:
            return
    raise PublicationError("acquisition history exceeds verification bound")


def workflow_runs(workflow, token):
    for page in range(1, 101):
        data = github_json(f"/actions/workflows/{workflow}/runs?per_page=100&page={page}", token)
        items = data.get("workflow_runs")
        if not isinstance(items, list):
            raise PublicationError("cannot verify prior candidates")
        yield from items
        if len(items) < 100:
            return
    raise PublicationError("workflow history exceeds verification bound")


def assert_no_pending_candidate(*, token, current_run, now=None):
    """Do not rebuild while a recoverable candidate is awaiting publication."""
    now = now or datetime.now(timezone.utc)
    pending = []
    for run in workflow_runs("weekly_build_options_universe.yml", token):
        if str(run.get("id")) == current_run or run.get("head_branch") != "main":
            continue
        if run.get("event") not in {"schedule", "workflow_dispatch"}:
            continue
        if run.get("status") in {"queued", "waiting", "requested", "pending"}:
            continue
        try:
            if run.get("status") != "completed":
                raise PublicationError("another acquisition is unresolved")
            started = datetime.fromisoformat(run["updated_at"].replace("Z", "+00:00"))
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise PublicationError("cannot determine prior run age") from exc
        if now - started > MAX_AGE:
            continue
        if run.get("status") != "completed":
            raise PublicationError("another acquisition is unresolved")
        steps = run_jobs(str(run["id"]), token)
        if (steps.get(STEP_UPLOAD, {}).get("conclusion") == "success" and
                steps.get(STEP_PUBLISH, {}).get("conclusion") != "success"):
            pending.append((str(run["id"]), str(run["run_attempt"])))
    if not pending:
        return
    recovered = set()
    for run in workflow_runs("recover_weekly_options_publication.yml", token):
        match = re.fullmatch(r"Weekly options recovery ([1-9][0-9]*):([1-9][0-9]*)", run.get("display_title", ""))
        if not match or run.get("head_branch") != "main" or run.get("event") != "workflow_dispatch":
            continue
        if run.get("status") != "completed" or run.get("conclusion") != "success":
            continue
        head = run.get("head_sha", "")
        if not SHA.fullmatch(head) or git("diff", "--quiet", "HEAD", head, "--", RECOVER_WORKFLOW,
                                         ".github/scripts/weekly_options_publication.py", check=False).returncode:
            continue
        if run_jobs(str(run["id"]), token).get(STEP_RECOVER, {}).get("conclusion") == "success":
            recovered.add(match.groups())
    if any(item not in recovered for item in pending):
        raise PublicationError("a retained candidate awaits publication; use recovery instead of acquisition")


def publish(directory, manifest, *, max_attempts=3):
    base = manifest["checkout_sha"]
    expected = {path: manifest["files"][path]["sha256"] for path in TARGETS}
    # Existing reference CSVs are UTF-8. Hash Git bytes directly: no decoding/newline conversion.
    def hashes(commit):
        result = {}
        for path in TARGETS:
            proc = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
            if proc.returncode:
                raise PublicationError("cannot inspect reference file at commit")
            result[path] = digest(proc.stdout)
        return result
    base_hashes = hashes(base)
    if tree_identity(base) != manifest["input_tree_sha256"]:
        raise PublicationError("candidate input identity does not match checkout")
    for _ in range(max_attempts):
        git("fetch", "--no-tags", "origin", "+refs/heads/main:refs/remotes/origin/main")
        tip = git("rev-parse", "refs/remotes/origin/main").stdout.strip()
        if git("merge-base", "--is-ancestor", base, tip, check=False).returncode:
            raise PublicationError("checkout is not an ancestor of main")
        if tree_identity(tip) != manifest["input_tree_sha256"]:
            raise PublicationError("generation inputs changed on main")
        current = hashes(tip)
        if current == expected:
            latest = git("ls-remote", "--heads", "origin", "refs/heads/main").stdout.split()
            if latest and latest[0] == tip:
                return tip, "ALREADY_PUBLISHED"
            continue
        if current != base_hashes:
            raise PublicationError("reference files changed on main; review required")
        with tempfile.TemporaryDirectory(prefix="weekly-options-publish-") as temp:
            worktree = Path(temp) / "checkout"
            git("worktree", "add", "--detach", worktree, tip)
            try:
                for path in TARGETS:
                    shutil.copyfile(directory / path, worktree / path)
                git("config", "user.name", "github-actions[bot]", cwd=worktree)
                git("config", "user.email", "github-actions[bot]@users.noreply.github.com", cwd=worktree)
                git("add", "--", *TARGETS, cwd=worktree)
                git("commit", "-m", "Update options universe & ETF mapping [skip ci]", cwd=worktree)
                commit = git("rev-parse", "HEAD", cwd=worktree).stdout.strip()
                pushed = git("push", "origin", "HEAD:refs/heads/main", cwd=worktree, check=False)
                if pushed.returncode == 0:
                    return commit, "PUBLISHED"
                # Includes ambiguous transport errors: refetch, then detect an
                # already-published candidate before attempting another push.
            finally:
                git("worktree", "remove", "--force", worktree, check=False)
    raise PublicationError("publication failed or main changed repeatedly; candidate retained")


def mark_success(manifest, *, max_attempts=3):
    """Update only this job after publication, with bounded conditional writes."""
    from core import storage
    from core.guard import _execution_registry_path, get_job_registry_defaults
    import pandas as pd

    generated = datetime.fromisoformat(manifest["generated_at"]).astimezone(timezone.utc)
    path = _execution_registry_path()
    defaults = get_job_registry_defaults("weekly_build_options_universe")
    for _ in range(max_attempts):
        stored = storage.read_bytes_with_revision(path)
        if stored.data is None:
            df = pd.DataFrame(columns=["job", "active", "last_execution", "check_window_hours"])
        else:
            df = pd.read_parquet(io.BytesIO(stored.data))
        for col in ("job", "active", "last_execution", "check_window_hours"):
            if col not in df.columns:
                df[col] = pd.NA
        mask = df["job"].astype(str).str.strip() == "weekly_build_options_universe"
        if mask.any():
            previous = df.loc[mask, "last_execution"].dropna()
            if not previous.empty:
                try:
                    latest = pd.to_datetime(previous, utc=True, errors="raise").max()
                except (TypeError, ValueError) as exc:
                    raise PublicationError("registry execution time is invalid") from exc
                if latest > pd.Timestamp(generated):
                    raise PublicationError("registry has a later execution; do not overwrite")
                if (pd.to_datetime(previous, utc=True) == pd.Timestamp(generated)).all() and len(previous) == int(mask.sum()):
                    return
            df.loc[mask, "last_execution"] = generated.isoformat()
            for col, fallback in (("active", defaults.get("active", "Yes")),
                                  ("check_window_hours", defaults.get("check_window_hours", 24))):
                df.loc[mask & df[col].isna(), col] = fallback
        else:
            new = {"job": "weekly_build_options_universe", "active": defaults.get("active", "Yes"),
                   "last_execution": generated.isoformat(), "check_window_hours": defaults.get("check_window_hours", 24)}
            df = pd.concat([df, pd.DataFrame([new])], ignore_index=True)
        data = io.BytesIO()
        df.to_parquet(data, index=False)
        try:
            storage.compare_and_swap_bytes(path, stored.revision, data.getvalue(),
                                           content_type="application/vnd.apache.parquet")
            return
        except storage.StoragePreconditionFailed:
            continue
    raise PublicationError("registry changed repeatedly; publication succeeded but marker is unconfirmed")


def refresh_main():
    git("fetch", "--no-tags", "origin", "+refs/heads/main:refs/remotes/origin/main")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("capture", "publish", "prebuild"))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--recovery", action="store_true")
    args = parser.parse_args()
    try:
        if args.mode == "prebuild":
            assert_no_pending_candidate(token=os.environ["GH_TOKEN"], current_run=os.environ["GITHUB_RUN_ID"])
            print("[PREBUILD] no retained candidate awaiting publication")
            return
        if args.directory is None:
            raise PublicationError("candidate directory is required")
        if args.mode == "capture":
            capture(args.directory, os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"])
            print("[BUILT_UNPUBLISHED] candidate captured")
            return
        manifest = read_candidate(args.directory)
        if args.recovery and (manifest["run_id"] != os.environ.get("SOURCE_RUN_ID") or
                              manifest["run_attempt"] != os.environ.get("SOURCE_RUN_ATTEMPT")):
            raise PublicationError("downloaded candidate does not match requested run")
        # Supersession checks may compare a later run's checkout with this one.
        # Fetch its commits before that comparison, then fetch again at publish.
        refresh_main()
        verify_source_and_supersession(manifest, token=os.environ["GH_TOKEN"],
                                       current_run=os.environ["GITHUB_RUN_ID"], recovery=args.recovery)
        commit, disposition = publish(args.directory, manifest)
        print(f"[{disposition}] commit={commit}", flush=True)
        mark_success(manifest)
        print("[REGISTRY] publication success marked", flush=True)
    except (PublicationError, KeyError) as exc:
        print(f"[PUBLICATION_FAILED] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
