from __future__ import annotations

# .github/scripts/run_stocks_eod_guarded.py

import subprocess
import os
import sys
import json
import tempfile
#from datetime import time
#from zoneinfo import ZoneInfo
from pathlib import Path
#import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # repo root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#from core.paths import DATA
#from core import storage
from core.health import run_combo_health, print_results, require_stock_eod_final_coverage
from core.guard import run_registry_guarded
#from core.signal_alerts import notify_on_signals
from core.notify import notify_combo_signals, notify_stock_eod_failure, report_delivery_warning, TelegramDeliveryError

# =======================================================
# ----- Config: Set job name constant for auidt log -----
# =======================================================
JOB_NAME = "stocks_eod"


def run_profile() -> None:
    # repo_root: .../stock-market-intel
    """root = Path(__file__).resolve().parents[2]"""
    root = ROOT  # reuse global ROOT

    cmds = [
        # 1) Acquire/reconcile/process the authoritative stock D/W/M family (no Q/Y)
        # ---------------------------------------------------------
        [sys.executable, str(root / "jobs" / "run_stock_eod_family.py")],

        # 2) Refresh ETF trends on weekly (middle) and daily (lower) timeframes
        # ----------------------------------------------------------------------
        [sys.executable, str(root / "jobs" / "run_etf_trends.py"), "weekly"],
        [sys.executable, str(root / "jobs" / "run_etf_trends.py"), "daily"],

        # 3) Rebuild daily-lower combos that depend on fresh D/W/M
        # ---------------------------------------------------------
        #   - DWM Shortlist
        [sys.executable, str(root / "jobs" / "run_combo.py"), "stocks", "stocks_c_dwm_shortlist"],

        #   - DWM Options-eligible
        [sys.executable, str(root / "jobs" / "run_combo.py"), "stocks", "stocks_c_dwm_all"],
    ]

    # A fresh local report binds coverage to this child invocation, not a later pointer.
    with tempfile.TemporaryDirectory(prefix="stock-eod-profile-") as directory:
        report_path = Path(directory) / "coverage.json"
        cmds[0] += ["--coverage-report", str(report_path)]
        coverage = None
        results = []
        try:
            for index, cmd in enumerate(cmds):
                print(f"[INFO] Running: {' '.join(cmd)}")
                result = subprocess.run(cmd, check=True)
                print(f"[INFO] Finished: {' '.join(cmd)} with return code {result.returncode}")
                if index == 0:
                    coverage = json.loads(report_path.read_text(encoding="utf-8"))
                    require_stock_eod_final_coverage(coverage)

            results += run_combo_health(combos=["stocks_c_dwm_shortlist"], universe_csv="shortlist_stocks.csv")
            results += run_combo_health(combos=["stocks_c_dwm_all"], universe_csv=None)
            print_results(results)
        except Exception as original_error:
            if coverage is None and report_path.exists():
                try:
                    coverage = json.loads(report_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
            try:
                notify_stock_eod_failure(
                    str(original_error), coverage,
                    [f"{r.name}: {r.details}" for r in results if not r.ok],
                )
            except Exception as notification_error:
                print(f"[NOTIFY][ERROR] Stock EOD failure notification failed: {notification_error}; "
                      f"original failure remains primary: {original_error}", flush=True)
            raise


def notify_after_success() -> None:
    for combo in ("stocks_c_dwm_shortlist", "stocks_c_dwm_all"):
        try:
            notify_combo_signals(combo, only_if_changed=False, route="stocks_eod")
        except TelegramDeliveryError as exc:
            report_delivery_warning(JOB_NAME, combo, exc.category, exc.status, "SUCCESS", exc.outcome,
                                    digest=exc.digest, attempt_id=exc.attempt_id, revision=exc.revision)
        except Exception as exc:
            report_delivery_warning(JOB_NAME, combo, type(exc).__name__, None, "SUCCESS", "NOTIFICATION_ERROR")


def main() -> None:
    manual = os.getenv("GITHUB_EVENT_NAME", "") == "workflow_dispatch"
    if manual:
        print("[INFO] Triggered via workflow_dispatch; bypassing registry guard.")
    completed = run_registry_guarded(job_name=JOB_NAME, fn=run_profile, bypass_registry=manual)
    if completed:
        notify_after_success()


if __name__ == "__main__":
    main()
