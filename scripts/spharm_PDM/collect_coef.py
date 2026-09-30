#!/usr/bin/env python3
import os
import sys
import re
import csv
import glob
import argparse

"""
python scripts/collect_coef.py \
  --coef_dir /path/to/spharm_outputs \
  --output_csv /path/to/all_coeffs.csv \
  --degree 15

"""

def parse_coef_text(text):
    """
    Parse SPHARM coefficients from text that may look like:
      { 256,{0.0, 0.0, 0.0}, {...}, ... }
    or newline/space/comma separated triples.
    Returns a flat list of floats in order.
    """
    # Remove outer braces
    cleaned = text.replace("{", " ").replace("}", " ").replace("\n", " ")
    # Split on comma or whitespace
    parts = re.split(r"[,\s]+", cleaned)
    coeffs = []
    for p in parts:
        if p == "" or p == "NULL":
            continue
        try:
            coeffs.append(float(p))
        except ValueError:
            # skip non-numeric tokens (e.g., counts like "256")
            pass
    return coeffs

def read_coef_file(path):
    with open(path, "r") as f:
        return parse_coef_text(f.read())

def main():
    ap = argparse.ArgumentParser(description="Aggregate SPHARM coefficients into a single CSV.")
    ap.add_argument("--coef_dir", required=True, help="Directory containing *.coef (or *_coef.*) files.")
    ap.add_argument("--output_csv", required=True, help="Path to write combined CSV.")
    args = ap.parse_args()

    patterns = [
        os.path.join(args.coef_dir, "*.coef"),
        os.path.join(args.coef_dir, "*_coef"),
        os.path.join(args.coef_dir, "*_coef.txt"),
        os.path.join(args.coef_dir, "*_coef.csv"),
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))
    files = sorted(set(files))

    if not files:
        print(f"No coef files found in {args.coef_dir}")
        sys.exit(1)

    rows = []
    max_len = 0
    for path in files:
        coeffs = read_coef_file(path)
        max_len = max(max_len, len(coeffs))
        subject = os.path.splitext(os.path.basename(path))[0]
        rows.append((subject, coeffs))

    header = ["subject"] + [f"c{i}" for i in range(max_len)]
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for subject, coeffs in rows:
            padded = coeffs + [""] * (max_len - len(coeffs))
            writer.writerow([subject] + padded)

    print(f"Wrote {len(rows)} rows to {args.output_csv} (max {max_len} coefficients)")

if __name__ == "__main__":
    main()