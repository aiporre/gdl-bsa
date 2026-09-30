"""
Prune running Optuna trials.

This script scans sqlite Optuna storage files (default: current directory, pattern "*_optuna.db"),
finds trials in state RUNNING and marks them PRUNED when they exceed a provided time threshold (in hours).

Usage examples:
  # dry-run, show running trials older than 24 hours
  python scripts/optuna_prune_running_trials.py --hours 24 --dry-run

  # actually prune trials older than 2 hours
  python scripts/optuna_prune_running_trials.py --hours 2 --confirm

  # prune across a specific DB file
  python scripts/optuna_prune_running_trials.py --db path/to/adni_optuna.db --hours 12 --confirm

Notes:
- The script uses Optuna's storage API to set a trial's state to PRUNED. This uses the study._storage API which
  is the practical way to update trial state for RDB-backed storages.
- Use --dry-run to inspect what would be changed. Use --confirm to actually make changes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import optuna


def find_db_files(dir_or_file: str | Path, pattern: str = "*_optuna.db") -> list[Path]:
    p = Path(dir_or_file)
    if p.is_file():
        return [p]
    return list(p.glob(pattern))


def get_study_names(storage_url: str) -> list[str]:
    try:
        summaries = optuna.study.get_all_study_summaries(storage=storage_url)
        return [s.study_name for s in summaries]
    except Exception as e:
        print(f"Could not list studies for storage {storage_url}: {e}")
        return []


def prune_running_trials_in_study(storage_url: str, study_name: str, hours_threshold: Optional[float], dry_run: bool = True) -> int:
    """
    Inspect a study and prune RUNNING trials older than hours_threshold (if provided).
    Returns number of trials pruned (or would be pruned in dry-run).
    """
    pruned_count = 0
    try:
        study = optuna.load_study(study_name=study_name, storage=storage_url)
    except Exception as e:
        print(f"Failed to load study {study_name} from {storage_url}: {e}")
        return 0

    now = datetime.now(timezone.utc)
    trials = study.trials  # list of FrozenTrial
    for t in trials:
        if t.state.name != "RUNNING":
            continue
        # Some trials may have no start time recorded
        start = getattr(t, "datetime_start", None)
        if start is None:
            age_hours = float("inf") if hours_threshold is not None else 0.0
        else:
            # t.datetime_start may be naive or tz-aware; normalize to UTC
            if start.tzinfo is None:
                start = start.replace(tzinfo=timezone.utc)
            age_hours = (now - start).total_seconds() / 3600.0

        should_prune = (hours_threshold is None) or (age_hours >= hours_threshold)

        print(f"Study={study_name} trial#{t.number} id={getattr(t, '_trial_id', getattr(t, 'trial_id', 'N/A'))} state={t.state} start={start} age_hours={age_hours:.2f} should_prune={should_prune}")

        if should_prune:
            if dry_run:
                pruned_count += 1
                continue
            # attempt to set trial state to PRUNED using storage API
            try:
                storage = study._storage  # type: ignore[attr-defined]
                trial_db_id = getattr(t, "_trial_id", None) or getattr(t, "trial_id", None)
                if trial_db_id is None:
                    print(f"  -> Cannot determine DB trial id for trial {t.number}; skipping")
                    continue
                storage.set_trial_state(trial_db_id, optuna.trial.TrialState.PRUNED)
                # some storage backends may also require a message; we keep it simple
                print(f"  -> Pruned trial #{t.number} (db id {trial_db_id})")
                pruned_count += 1
            except Exception as e:
                print(f"  -> Failed to prune trial #{t.number}: {e}")
    return pruned_count


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prune running Optuna trials across sqlite DBs")
    parser.add_argument("--db", type=str, default=".",
                        help="Path to a single sqlite DB file or a directory to search for '*_optuna.db' (default: current dir)")
    parser.add_argument("--pattern", type=str, default="*_optuna.db",
                        help="Glob pattern to match DB files when --db is a directory (default: '*_optuna.db')")
    parser.add_argument("--hours", type=float, default=None,
                        help="Threshold in hours: only prune RUNNING trials older than this. If omitted, prune all RUNNING trials.")
    parser.add_argument("--study", type=str, default=None,
                        help="If provided, limit to this study name (exact match).")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="Do not change anything, only print what would be pruned.")
    parser.add_argument("--confirm", action="store_true", default=False,
                        help="Actually perform pruning. Without this flag the script will not change trial states.")
    args = parser.parse_args(argv)

    db_files = find_db_files(args.db, pattern=args.pattern)
    if not db_files:
        print(f"No DB files found in '{args.db}' with pattern '{args.pattern}'")
        return 1

    total_pruned = 0
    for db in db_files:
        storage_url = f"sqlite:///{db.resolve()}"
        print(f"\nProcessing DB: {db} (storage={storage_url})")
        study_names = get_study_names(storage_url)
        if not study_names:
            print("  No studies found in this DB")
            continue
        for sname in study_names:
            if args.study and sname != args.study:
                continue
            print(f"  Study: {sname}")
            pruned = prune_running_trials_in_study(storage_url, sname, args.hours, dry_run=not args.confirm)
            print(f"  -> {'would prune' if not args.confirm else 'pruned'} {pruned} trial(s) in study {sname}")
            total_pruned += pruned

    print(f"\nTotal {'would prune' if not args.confirm else 'pruned'}: {total_pruned} trial(s)")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
