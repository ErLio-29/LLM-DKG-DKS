from __future__ import annotations

import argparse

import sys

from collections import Counter

from pathlib import Path

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))

from mff.DataLoader import preprocess_mff_dataset

from mff.MFFConfigs import (

    DEFAULT_N_VARS,

    DEFAULT_SPLIT_SEED,

    DEFAULT_STRIDE,

    DEFAULT_TRAIN_RATIO,

    DEFAULT_WINDOW_SIZE,

)

from mff.utils import write_json

def main() -> None:

    parser = argparse.ArgumentParser(description="Extract MFF window features with a leakage-free within-sequence split.")

    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets"))

    parser.add_argument("--output-dir", type=Path, default=Path("datasets/preprocessed_mff"))

    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)

    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)

    parser.add_argument("--n-vars", type=int, default=DEFAULT_N_VARS)

    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)

    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)

    parser.add_argument("--skip-cwt", action="store_true")

    args = parser.parse_args()

    if int(args.stride) < int(args.window_size):

        raise SystemExit(

            "Leakage-free protocol requires stride >= window_size, got window_size=%s, stride=%s"

            % (args.window_size, args.stride)

        )

    summary = preprocess_mff_dataset(

        args.dataset_dir,

        args.output_dir,

        window_size=args.window_size,

        stride=args.stride,

        include_cwt=not args.skip_cwt,

        n_vars=args.n_vars,

        train_ratio=args.train_ratio,

        seed=args.seed,

        overwrite=True,

    )

    write_json(args.output_dir / "preprocess_summary.json", summary)

    write_json(args.output_dir / "manifest.json", summary)

    import numpy as np

    hist = {"train": Counter(), "test": Counter()}

    leakage_conflicts = 0

    min_gaps = []

    for stem_path in sorted((args.output_dir / "train").glob("*.npz")):

        stem = stem_path.stem

        tr = np.load(args.output_dir / "train" / ("%s.npz" % stem), allow_pickle=True)

        for fid in tr["fault_ids"].tolist():

            hist["train"][int(fid)] += 1

        te_path = args.output_dir / "test" / ("%s.npz" % stem)

        if not te_path.exists():

            continue

        te = np.load(te_path, allow_pickle=True)

        for fid in te["fault_ids"].tolist():

            hist["test"][int(fid)] += 1

        tr_sorted = np.sort(tr["window_starts"].astype(np.int64))

        best = None

        for s in te["window_starts"].astype(np.int64):

            pos = int(np.searchsorted(tr_sorted, int(s)))

            cands = []

            if pos < tr_sorted.size:

                cands.append(int(tr_sorted[pos]))

            if pos > 0:

                cands.append(int(tr_sorted[pos - 1]))

            local = min(abs(int(s) - c) for c in cands)

            best = local if best is None else min(best, local)

            if local < int(args.window_size):

                leakage_conflicts += 1

        if best is not None:

            min_gaps.append(int(best))

    summary["label_histogram"] = {k: dict(sorted(v.items())) for k, v in hist.items()}

    summary["leakage_audit"] = {

        "min_start_gap_required": int(args.window_size),

        "min_start_gap_observed": int(min(min_gaps)) if min_gaps else None,

        "n_test_windows_within_gap_of_train": int(leakage_conflicts),

        "leakage_free": leakage_conflicts == 0,

    }

    write_json(args.output_dir / "preprocess_summary.json", summary)

    write_json(args.output_dir / "manifest.json", summary)

    print("Wrote features to %s" % args.output_dir)

    print("label_histogram: %s" % summary["label_histogram"])

    print("leakage_audit: %s" % summary["leakage_audit"])

    if leakage_conflicts:

        raise SystemExit("Temporal leakage detected: %s conflicting test windows" % leakage_conflicts)

if __name__ == "__main__":

    main()
