import sqlite3
import sys

def main():
    if len(sys.argv) < 2:
        print("Usage: python optuna_trial_counts.py /path/to/optuna.db")
        sys.exit(1)
    db_path = sys.argv[1]
    study_name = sys.argv[2] #"A_monet_study"  # Change as needed

    query = """
    SELECT
        s.study_name,
        t.state,
        COUNT(*) AS trial_count
    FROM
        studies s
        JOIN trials t ON s.study_id = t.study_id
    WHERE
        s.study_name = ?
    GROUP BY
        s.study_name, t.state;
    """

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(query, (study_name,))
    rows = cursor.fetchall()
    print(f"{'study_name':<24}{'state':<12}{'trial_count':<12}")
    print("-" * 48)
    for row in rows:
        print(f"{row[0]:<24}{row[1]:<12}{row[2]:<12}")
    conn.close()

if __name__ == "__main__":
    main()
