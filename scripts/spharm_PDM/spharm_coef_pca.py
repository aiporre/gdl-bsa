#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.decomposition import PCA

# Optional: pandas is not required for CSV output
try:
    import pandas as pd
except ImportError:
    pd = None

@dataclass(frozen=True)
class CoefRowIndex:
    l: int
    m: int
    part: str  # "real" or "imag"

def index_to_l_m_part(i: int, L: int) -> CoefRowIndex:
    # SPHARM-PDM row indexing (m >= 0):
    # m=0: row = l^2 (real)
    # m>0: row = l^2 + 2m - 1 (real), row = l^2 + 2m (imag)
    if i < 0 or i >= (L + 1) ** 2:
        raise IndexError(f"Row index {i} out of range for L={L}")
    l = int(np.floor(np.sqrt(i)))
    if (l + 1) ** 2 <= i:
        l += 1
    base = l * l
    offset = i - base
    if offset == 0:
        return CoefRowIndex(l=l, m=0, part="real")
    m = (offset + 1) // 2
    part = "real" if (offset % 2 == 1) else "imag"
    return CoefRowIndex(l=l, m=m, part=part)

def parse_spharm_coef(coef_path: Path, L: int = 15, validate_count: bool = True) -> Tuple[np.ndarray, List[CoefRowIndex]]:
    text = coef_path.read_text(encoding="utf-8", errors="ignore")
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not nums:
        raise ValueError(f"No numeric tokens found in {coef_path}")
    N_file = int(float(nums[0]))
    N_expected = (L + 1) ** 2
    if validate_count and N_file != N_expected:
        raise ValueError(f"Row count mismatch in {coef_path}: N={N_file}, expected {N_expected} for L={L}")
    floats = np.array([float(x) for x in nums[1:]], dtype=np.float64)
    needed = 3 * N_file
    if floats.size < needed:
        raise ValueError(f"Not enough floats in {coef_path}: need {needed}, found {floats.size}")
    if floats.size > needed:
        floats = floats[:needed]
    coeffs = floats.reshape(N_file, 3)
    idx = [index_to_l_m_part(i, L=L) for i in range(N_file)]
    return coeffs, idx

def main():
    ap = argparse.ArgumentParser(description="PCA on SPHARM ellalign coefficients.")
    ap.add_argument("--coef_dir", required=True, help="Directory containing *ellalign.coef files.")
    ap.add_argument("--output_scores", required=True, help="CSV for PCA scores (subjects x PCs).")
    ap.add_argument("--output_components", required=True, help="CSV for PCA components (PCs x features).")
    ap.add_argument("--degree", type=int, default=15, help="SPHARM degree L (default 15 -> 256 rows).")
    ap.add_argument("--n_components", type=int, default=None, help="Number of PCs (default: min(n_samples, n_features)).")
    ap.add_argument("--no-validate", action="store_true", help="Skip row-count validation.")
    args = ap.parse_args()

    coef_dir = Path(args.coef_dir)
    files = sorted(coef_dir.glob("*ellalign.coef"))
    if not files:
        print(f"No *ellalign.coef files found in {coef_dir}")
        return 1

    subjects = []
    data = []
    for path in files:
        try:
            coeffs, _ = parse_spharm_coef(path, L=args.degree, validate_count=not args.no_validate)
        except Exception as e:
            print(f"Skipping {path.name}: {e}")
            continue
        # flatten (cx, cy, cz) stacked
        flat = coeffs.reshape(-1)
        subjects.append(path.stem)
        data.append(flat)

    if not data:
        print("No valid coef files parsed.")
        return 1

    X = np.vstack(data)
    n_components = args.n_components
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X)  # shape: (n_samples, k)
    components = pca.components_   # shape: (k, n_features)
    expl_var = pca.explained_variance_ratio_

    # Write scores CSV
    import csv
    with open(args.output_scores, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["subject"] + [f"PC{i+1}" for i in range(scores.shape[1])] + ["explained_variance_ratio_sum"]
        writer.writerow(header)
        for subj, row in zip(subjects, scores):
            writer.writerow([subj] + list(row) + [expl_var.sum()])

    # Write components CSV
    with open(args.output_components, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["component"] + [f"feat{i}" for i in range(components.shape[1])] + ["explained_variance_ratio"]
        writer.writerow(header)
        for i, (comp, evr) in enumerate(zip(components, expl_var), start=1):
            writer.writerow([f"PC{i}"] + list(comp) + [evr])

    print(f"Wrote PCA scores to {args.output_scores}")
    print(f"Wrote PCA components to {args.output_components}")
    return 0

if __name__ == "__main__":
    sys.exit(main())