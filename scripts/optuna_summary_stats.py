"""
Produce a summary table for Optuna studies stored in sqlite DBs.

For each study this script prints:
 - total trials
 - counts by state (COMPLETE, PRUNED, RUNNING, WAITING, etc.)
 - best trial number and value (if any)
 - simple best params summary
 - duration statistics (mean/median/min/max in hours) computed from trials with start/complete timestamps

Usage examples:
  python scripts/optuna_summary_stats.py --db . --hours 24
  python scripts/optuna_summary_stats.py --db path/to/my_optuna.db --study my_study --save-csv out.csv

The script prints a pandas DataFrame to stdout and can optionally save the result as CSV.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import json
import numpy as np
import pandas as pd
import optuna


def find_db_files(dir_or_file: str | Path, pattern: str = "*_optuna.db") -> list[Path]:
    p = Path(dir_or_file)
    if p.is_file():
        return [p]
    return list(p.glob(pattern))


def study_summary_from_db(storage_url: str, study_name: str) -> dict:
    """Return a dict with summary statistics for the given study."""
    try:
        study = optuna.load_study(study_name=study_name, storage=storage_url)
    except Exception as e:
        return {"study": study_name, "error": f"Failed to load study: {e}"}

    trials = study.trials
    total = len(trials)

    # count states
    state_counts = {}
    for t in trials:
        name = t.state.name
        state_counts[name] = state_counts.get(name, 0) + 1

    # best trial info (if any completed trials exist)
    best_value = None
    best_trial_num = None
    best_params_str = None
    try:
        bt = study.best_trial
        if bt is not None:
            best_value = getattr(bt, 'value', None)
            best_trial_num = getattr(bt, 'number', None)
            # params may be large; create a compact JSON string
            try:
                best_params_str = json.dumps(bt.params, sort_keys=True)
            except Exception:
                best_params_str = str(bt.params)
    except Exception:
        # study.best_trial may raise if no complete trials
        best_value = None
        best_trial_num = None
        best_params_str = None

    # durations
    now = datetime.now(timezone.utc)
    durations_hours = []
    durations_running_hours = []
    for t in trials:
        start = getattr(t, 'datetime_start', None)
        complete = getattr(t, 'datetime_complete', None)
        if start is None:
            continue
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if complete is None:
            # running or not finished
            dur = (now - start).total_seconds() / 3600.0
            durations_running_hours.append(dur)
        else:
            if complete.tzinfo is None:
                complete = complete.replace(tzinfo=timezone.utc)
            dur = (complete - start).total_seconds() / 3600.0
            durations_hours.append(dur)

    def compute_stats(arr: list[float]):
        if not arr:
            return (None, None, None, None)
        a = np.array(arr, dtype=float)
        return (float(np.mean(a)), float(np.median(a)), float(np.min(a)), float(np.max(a)))

    mean_dur, median_dur, min_dur, max_dur = compute_stats(durations_hours)
    mean_run, med_run, min_run, max_run = compute_stats(durations_running_hours)

    row = {
        "study": study_name,
        "total_trials": total,
        "state_counts": state_counts,
        "best_trial": best_trial_num,
        "best_value": best_value,
        "best_params": best_params_str,
        "mean_duration_h": mean_dur,
        "median_duration_h": median_dur,
        "min_duration_h": min_dur,
        "max_duration_h": max_dur,
        "mean_running_duration_h": mean_run,
        "n_running": state_counts.get('RUNNING', 0),
        "n_complete": state_counts.get('COMPLETE', 0),
        "n_pruned": state_counts.get('PRUNED', 0),
        "n_waiting": state_counts.get('WAITING', 0),
    }
    return row


def summarize_databases(db_paths: list[Path], study_filter: Optional[str] = None) -> pd.DataFrame:
    rows = []
    for db in db_paths:
        storage_url = f"sqlite:///{db.resolve()}"
        try:
            summaries = optuna.study.get_all_study_summaries(storage=storage_url)
            study_names = [s.study_name for s in summaries]
        except Exception as e:
            rows.append({"study": f"(db-error){db.name}", "error": f"Could not list studies: {e}"})
            continue
        for s in study_names:
            if study_filter and s != study_filter:
                continue
            try:
                row = study_summary_from_db(storage_url, s)
                # annotate DB file name
                row["db_file"] = db.name
                rows.append(row)
            except Exception as e:
                rows.append({"study": s, "db_file": db.name, "error": str(e)})
    if not rows:
        return pd.DataFrame()

    # Normalize rows into a DataFrame
    df = pd.json_normalize(rows)
    # Expand state_counts to separate columns if present
    if 'state_counts' in df.columns:
        state_df = df['state_counts'].apply(lambda x: x if isinstance(x, dict) else {})
        state_expanded = pd.json_normalize(state_df)
        # prefix
        state_expanded.columns = [f"state_{c}" for c in state_expanded.columns]
        df = pd.concat([df.drop(columns=['state_counts']), state_expanded], axis=1)

    # reorder some useful columns
    cols = [c for c in ["db_file", "study", "total_trials", "n_complete", "n_pruned", "n_running", "n_waiting", "best_trial", "best_value", "best_params", "mean_duration_h", "median_duration_h", "min_duration_h", "max_duration_h"] if c in df.columns]
    other_cols = [c for c in df.columns if c not in cols]
    df = df[cols + other_cols]
    return df


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize Optuna sqlite DB studies")
    parser.add_argument("--db", type=str, default='.', help="Path to DB file or directory to search for '*_optuna.db'")
    parser.add_argument("--pattern", type=str, default='*_optuna.db', help="Glob pattern when --db is a directory")
    parser.add_argument("--study", type=str, default=None, help="Optional study name to filter")
    parser.add_argument("--save-csv", type=str, default=None, help="Path to save CSV summary (optional)")
    parser.add_argument("--show-all-states", action='store_true', help="Show expanded state counts columns if available")
    args = parser.parse_args(argv)

    db_files = find_db_files(args.db, args.pattern)
    if not db_files:
        print(f"No DB files found in '{args.db}' with pattern '{args.pattern}'")
        return 1

    df = summarize_databases(db_files, study_filter=args.study)
    if df.empty:
        print("No studies found or no rows to summarize.")
        return 0

    # Print nicely
    pd.set_option('display.max_colwidth', 200)
    print('\nOptuna studies summary:\n')
    print(df.to_string(index=False))

    if args.save_csv:
        try:
            df.to_csv(args.save_csv, index=False)
            print(f"\nSaved summary to {args.save_csv}")
        except Exception as e:
            print(f"Failed to save CSV: {e}")
            return 2

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
