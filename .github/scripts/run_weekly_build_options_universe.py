from __future__ import annotations

# .github/scripts/run_stocks_weekly_rollup_guarded.py
# (options_eligible + symbol_to_etf_options_eligible)

import os
import subprocess
import sys
import tempfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.guard import now_ny, run_registry_guarded

# =======================================================
# ----- Config: Set job name constant for auidt log -----
# =======================================================
JOB_NAME = "weekly_build_options_universe"

# =======================================================
# ---- Options universe sanity thresholds ----
# =======================================================
# Additionally, require the new universe to be at least X% of the previous file’s size.
# If previous file is missing (first run), this check is skipped.
MIN_PCT_OF_PREV = float(os.getenv("OPTIONS_UNIVERSE_MIN_PCT_OF_PREV", "0.75"))


def _count_symbols(csv_path: Path) -> int:
    df = pd.read_csv(csv_path)
    for col in ("symbol", "Symbol", "ticker", "Ticker"):
        if col in df.columns:
            return df[col].dropna().astype(str).str.strip().str.upper().nunique()
    raise ValueError(f"{csv_path} must contain a symbol/ticker column")


def validate_options_universe(root: Path) -> None:
    """
    Fail loudly if options universe looks wrong.
    Checks:
      - options_eligible.csv exists and has enough symbols
      - compare to previous file count (if any)
      - mapping exists and is not tiny relative to universe
    """
    ref_dir = root / "ref"

    universe_path = ref_dir / "options_eligible.csv"
    mapping_path = ref_dir / "symbol_to_etf_options_eligible.csv"

    if not universe_path.exists():
        raise RuntimeError(f"[FATAL] Missing options universe file: {universe_path}")

    new_n = _count_symbols(universe_path)

    # Compare to previous committed file count (works because checkout is before the build;
    # after build, the file is overwritten, but git can still show HEAD^ only after commit.
    # Instead, we compare against the *pre-build* count captured earlier in run_profile().
    # We'll pass that in via env var if available; otherwise skip.
    prev_n_str = os.getenv("OPTIONS_UNIVERSE_PREV_COUNT", "").strip()
    if prev_n_str.isdigit():
        prev_n = int(prev_n_str)
        if prev_n > 0:
            pct = new_n / prev_n
            if pct < MIN_PCT_OF_PREV:
                raise RuntimeError(
                    f"[FATAL] options_eligible shrank too much: {new_n} vs prev {prev_n} "
                    f"({pct:.1%} < {MIN_PCT_OF_PREV:.0%}). Likely transient data/API issue."
                )

    # Mapping sanity (optional but useful)
    if not mapping_path.exists():
        raise RuntimeError(f"[FATAL] Missing ETF mapping file: {mapping_path}")

    map_n = _count_symbols(
        mapping_path
    )  # counts unique 'symbol' column values if present
    # mapping can be slightly smaller, but shouldn’t be *wildly* smaller
    if map_n < int(0.80 * new_n):
        raise RuntimeError(
            f"[FATAL] ETF mapping too small relative to universe: mapping {map_n}, universe {new_n}."
        )

    # print(f"[HEALTH] ✅ options_eligible OK — {new_n} symbols (mapping ~{map_n})")
    print(
        f"[HEALTH] ✅ options_eligible OK — "
        f"{new_n} symbols ({new_n / prev_n:.0%} of previous)"
        if prev_n_str.isdigit()
        else f"[HEALTH] ✅ options_eligible OK — {new_n} symbols"
    )


def run_profile() -> None:
    root = Path(__file__).resolve().parents[2]

    # Capture previous count BEFORE rebuild (so we can compare shrinkage)
    prev_path = root / "ref" / "options_eligible.csv"
    if prev_path.exists():
        try:
            os.environ["OPTIONS_UNIVERSE_PREV_COUNT"] = str(_count_symbols(prev_path))
        except Exception:
            # If previous file is malformed, just skip pct check
            os.environ["OPTIONS_UNIVERSE_PREV_COUNT"] = ""
    else:
        os.environ["OPTIONS_UNIVERSE_PREV_COUNT"] = ""

    cmds = [
        # ---------------------------------------------------------
        # 1) Refresh universes
        # ---------------------------------------------------------
        [sys.executable, str(root / "jobs" / "run_build_options_universe.py")],
    ]

    # An explicit local receipt prevents a no-result acquisition from reusing
    # old reference files as though a new candidate had been generated.
    with tempfile.TemporaryDirectory(prefix="weekly-options-build-") as directory:
        receipt = Path(directory) / "built.txt"
        previous = os.environ.get("OPTIONS_BUILD_RECEIPT")
        os.environ["OPTIONS_BUILD_RECEIPT"] = str(receipt)
        try:
            for cmd in cmds:
                print(f"[INFO] Running: {' '.join(cmd)}")
                subprocess.run(cmd, check=True)
            if not receipt.is_file() or receipt.read_text(encoding="utf-8") != "built\n":
                raise RuntimeError("options universe build produced no candidate")
        finally:
            if previous is None:
                os.environ.pop("OPTIONS_BUILD_RECEIPT", None)
            else:
                os.environ["OPTIONS_BUILD_RECEIPT"] = previous

    # ✅ Sanity-check outputs (fail loudly if bad)
    validate_options_universe(root)


def _set_built_output() -> None:
    output = os.getenv("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as stream:
            stream.write("built=true\n")


def main() -> None:
    event_name = os.getenv("GITHUB_EVENT_NAME", "")

    # Manual runs:
    # - bypass registry check so you can force a run anytime
    # - still mark successful execution afterward
    if event_name == "workflow_dispatch":
        print("[INFO] Triggered via workflow_dispatch; bypassing registry guard.")
        executed = run_registry_guarded(
            job_name=JOB_NAME,
            fn=run_profile,
            bypass_registry=True,
            mark_on_success=False,
        )
        if executed:
            print("[BUILT] options universe validated; publication pending.")
            _set_built_output()
        return

    # ✅ Scheduled runs: enforce DST-aware time window
    now_time = now_ny()
    # weekday = now.weekday()  # Monday=0 ... Sunday=6
    weekday = now_time.weekday()  # Monday=0 ... Sunday=6

    # Require Sunday (6)
    if weekday != 6:
        print(
            f"[INFO] Today ({now_time.date()}) is not Sunday in NY. "
            "Skipping options-universe build."
        )
        return

    """
    now_min = minutes_since_midnight(now_time)
    target_min = minutes_since_midnight(TARGET_TIME)
    diff = abs(now_min - target_min)

    if diff > TOLERANCE_MIN:
        print(
            f"[INFO] {now_time} local (NY) is outside +/-{TOLERANCE_MIN} minutes "
            f"of target {TARGET_TIME}. Skipping options-universe build."
        )
        sys.exit(0)
    """

    """print(f"[INFO] Within window at {now_time} NY. Running weekly stocks rollup profile...")"""
    # Scheduled runs:
    # - obey execution registry (active flag + last_execution/check_window_hours)
    executed = run_registry_guarded(
        job_name=JOB_NAME,
        fn=run_profile,
        bypass_registry=False,
        mark_on_success=False,
    )
    if executed:
        print("[BUILT] options universe validated; publication pending.")
        _set_built_output()
    else:
        print("[SKIP] options universe build was not executed.")


if __name__ == "__main__":
    main()
