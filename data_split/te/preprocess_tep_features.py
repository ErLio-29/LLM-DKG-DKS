from __future__ import annotations
import argparse
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from te.DataLoader import preprocess_tep_dataset
from te.utils import write_json
DEFAULT_WINDOW_SIZE = 50
DEFAULT_STRIDE = 10
def main() -> None:
    parser = argparse.ArgumentParser(description="Extract TE window features on the official Braatz train/test files.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/data_tep/TEP-dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/preprocessed_tep"))
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--skip-cwt", action="store_true")
    args = parser.parse_args()
    summary = preprocess_tep_dataset(
        args.dataset_dir, args.output_dir,
        window_size=args.window_size, stride=args.stride,
        include_cwt=not args.skip_cwt,
    )
    write_json(args.output_dir / "preprocess_summary.json", summary)
    write_json(args.output_dir / "manifest.json", summary)
    print("Wrote features to %s" % args.output_dir)
if __name__ == "__main__":
    main()
