#!/usr/bin/env python3
"""
Pretty-print the best Optuna trial (value + params) as a pandas table.

Usage:
  python optuna_best_pretty.py /path/to/optuna.db STUDY_NAME --maximize
  python optuna_best_pretty.py /path/to/optuna.db STUDY_NAME --minimize
  python optuna_best_pretty.py /path/to/optuna.db STUDY_NAME --minimize --csv out_dir_or_prefix

Notes:
- Works for common Optuna SQLite schemas where params are stored in `trial_params`.
- Also supports older schemas that store params in `trials.params`.
- For multi-objective studies, use specialized Optuna tools.
"""

import argparse
import os
import sqlite3
import sys
import pandas as pd


def table_has_column(cur, table: str, column: str) -> bool:
    """Check if a table has a specific column."""
    try:
        cur.execute(f"PRAGMA table_info({table});")
        return column in [r[1] for r in cur.fetchall()]
    except sqlite3.OperationalError:
        return False


def detect_complete_state_filter(cur) -> str:
    """Detect if state is stored as int enum (COMPLETE=1) or string 'COMPLETE'."""
    try:
        cur.execute("SELECT state FROM trials LIMIT 1;")
        row = cur.fetchone()
        if row is not None and isinstance(row[0], int):
            return "t.state = 1"
    except sqlite3.OperationalError:
        pass
    return "t.state = 'COMPLETE'"


def validate_database(db_path: str) -> None:
    """Validate that the database file exists and is readable."""
    if not os.path.exists(db_path):
        print(f"Error: Database file not found at '{db_path}'", file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(db_path):
        print(f"Error: '{db_path}' is not a file", file=sys.stderr)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(
        description="Pretty-print the best Optuna trial from SQLite database."
    )
    ap.add_argument("db_path", help="Path to optuna SQLite DB (optuna.db)")
    ap.add_argument("study_name", help="Optuna study name")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--maximize", action="store_true", help="Select highest value")
    g.add_argument("--minimize", action="store_true", help="Select lowest value")
    ap.add_argument("--csv", default=None, help="Optional: write tables to CSV (dir or prefix path)")
    args = ap.parse_args()

    # Validate database path
    validate_database(args.db_path)

    order = "ASC" if args.minimize else "DESC"

    # Connect to database with error handling
    try:
        conn = sqlite3.connect(args.db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
    except sqlite3.DatabaseError as e:
        print(f"Error connecting to database: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        # Check for multi-objective studies
        if not table_has_column(cur, "trials", "value"):
            print(
                "Error: This study appears to be multi-objective (no single 'value' column).\n"
                "Use Optuna's built-in tools for multi-objective optimization analysis.",
                file=sys.stderr
            )
            conn.close()
            sys.exit(1)

        state_filter = detect_complete_state_filter(cur)

        # 1) Find best trial
        best_trial_q = f"""
        SELECT s.study_name, t.trial_id, t.state, t.value
        FROM studies s
        JOIN trials t ON s.study_id = t.study_id
        WHERE s.study_name = ? AND {state_filter}
        ORDER BY t.value {order}
        LIMIT 1;
        """
        cur.execute(best_trial_q, (args.study_name,))
        best = cur.fetchone()

        if not best:
            print(f"No completed trials found for study '{args.study_name}'.", file=sys.stderr)
            conn.close()
            sys.exit(1)

        study_name, trial_id, state, value = best

        # 2) Pull params
        if table_has_column(cur, "trials", "params"):
            cur.execute("SELECT params FROM trials WHERE trial_id = ?;", (trial_id,))
            blob = cur.fetchone()[0]
            params_df = pd.DataFrame([("params_blob", str(blob))], columns=["param", "value"])
        elif table_has_column(cur, "trial_params", "trial_id"):
            cur.execute(
                """
                SELECT param_name, param_value
                FROM trial_params
                WHERE trial_id = ?
                ORDER BY param_name ASC;
                """,
                (trial_id,),
            )
            params = cur.fetchall()
            params_df = pd.DataFrame(params, columns=["param", "value"])
        else:
            params_df = pd.DataFrame(columns=["param", "value"])

    except sqlite3.OperationalError as e:
        print(f"Database query error: {e}", file=sys.stderr)
        conn.close()
        sys.exit(1)
    finally:
        conn.close()

    # 3) Build pretty tables
    summary_df = pd.DataFrame(
        [{
            "study_name": study_name,
            "trial_id": trial_id,
            "state": state,
            "value": value,
        }]
    )

    pd.set_option("display.width", 140)
    pd.set_option("display.max_colwidth", 140)
    pd.set_option("display.max_rows", 500)

    print("\n=== Best Trial Summary ===")
    print(summary_df.to_string(index=False))

    print("\n=== Best Trial Params ===")
    if len(params_df):
        params_df = params_df.sort_values("param").reset_index(drop=True)
        print(params_df.to_string(index=False))
    else:
        print("(no params found)")

    # 4) Optional CSV export
    if args.csv:
        out = args.csv
        if os.path.isdir(out):
            summary_path = os.path.join(out, f"{study_name}_best_summary.csv")
            params_path = os.path.join(out, f"{study_name}_best_params.csv")
        else:
            base, ext = os.path.splitext(out)
            ext = ext or ".csv"
            summary_path = f"{base}_summary{ext}"
            params_path = f"{base}_params{ext}"

        try:
            summary_df.to_csv(summary_path, index=False)
            params_df.to_csv(params_path, index=False)
            print(f"\nWrote:\n  {summary_path}\n  {params_path}")
        except IOError as e:
            print(f"Error writing CSV files: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()