"""
Post-process inference output CSVs (the files in `results/`).

Adds three columns to each input:
    - mapped_category           : schema-corrected target via v1/v2 source mapping
                                  (delegates to the International News splitter when needed)
    - mapped_category_source    : 'v1' | 'v2' | 'split'  (audit trail)
    - predicted_category_display : display-layer relabel of `predicted_category`
                                   (e.g. 'Tech and Business' → 'Business and Economy')
    - mapped_category_display    : display-layer relabel of `mapped_category`

Usage
-----
    # single file
    python scripts/postprocess_inference.py results/news_2603_results.csv

    # all results files in default location
    python scripts/postprocess_inference.py --all

Output goes to `results/postprocessed/` by default; pass an explicit path to
override.

Why this exists
---------------
The model's `predicted_category` is what DistilBERT chose from the title/tag
text. The `mapped_category` is what the source taxonomy says the label
*should* be (e.g. `Taiwan-US Relations` source → `US Relations` target). They
are independent signals that together expose:

  - model errors (mapped != predicted, source label is reliable)
  - schema-drift issues (mapped came from `split` reason)
  - low-quality source labels (predicted disagrees confidently)

Downstream tools should usually display `predicted_category_display` (model
output, relabeled for clarity), and use `mapped_category` for auditing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.category_mapping_v2 import apply_mapping, to_display_label  # type: ignore  # noqa: E402

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "postprocessed"


def postprocess(input_path: Path, output_path: Path | None = None) -> pd.DataFrame:
    """Read inference CSV, enrich with mapping + display labels, write enriched CSV."""
    df = pd.read_csv(input_path)

    # Schema mapping (writes mapped_category + mapped_category_source)
    df = apply_mapping(df)

    # Display-layer relabel for downstream / report consumption
    df["predicted_category_display"] = df["predicted_category"].map(to_display_label)
    df["mapped_category_display"] = df["mapped_category"].map(to_display_label)

    if output_path is None:
        output_path = DEFAULT_OUTPUT_DIR / input_path.name
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    return df


def _summarize(df: pd.DataFrame, name: str) -> None:
    print(f"\n=== {name} (n={len(df)}) ===")
    print("  predicted vs mapped agreement: "
          f"{(df['predicted_category'] == df['mapped_category']).mean():.1%}")
    print("  mapping source breakdown:")
    for k, v in df["mapped_category_source"].value_counts().items():
        print(f"    {k}: {v}")
    print("  display label distribution (top 5):")
    for k, v in df["predicted_category_display"].value_counts().head(5).items():
        print(f"    {k}: {v}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("input", nargs="?", type=Path,
                        help="input CSV path (omit if using --all)")
    parser.add_argument("output", nargs="?", type=Path,
                        help="output CSV path (default: results/postprocessed/<name>)")
    parser.add_argument("--all", action="store_true",
                        help=f"process every *_results.csv under {DEFAULT_RESULTS_DIR}")
    args = parser.parse_args()

    if args.all:
        files = sorted(DEFAULT_RESULTS_DIR.glob("*_results.csv"))
        if not files:
            print(f"No *_results.csv files in {DEFAULT_RESULTS_DIR}")
            sys.exit(1)
        print(f"Processing {len(files)} files ...")
        for f in files:
            out = DEFAULT_OUTPUT_DIR / f.name
            df = postprocess(f, out)
            _summarize(df, f.name)
            print(f"  saved: {out}")
    else:
        if args.input is None:
            parser.error("input path required (or use --all)")
        df = postprocess(args.input, args.output)
        _summarize(df, args.input.name)
        out = args.output or DEFAULT_OUTPUT_DIR / args.input.name
        print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
