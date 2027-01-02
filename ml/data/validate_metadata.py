import json
from pathlib import Path

from ml.data.validate import (
    validate_metadata,
    validate_split_overlap,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
OUTPUT_DIR = PROJECT_ROOT / "data" / "validated"

def main():

    for split in ["train", "test"]:
        if (OUTPUT_DIR / f"{split}_validated.parquet").exists():
            continue

        report = validate_metadata(
            manifest_path=MANIFEST_DIR / f"{split}.parquet",
            output_dir=OUTPUT_DIR,
            expected_split=split,
        )

        print(json.dumps(report, indent=4))

    overlap = validate_split_overlap(
        train_path=MANIFEST_DIR / "train.parquet",
        test_path=MANIFEST_DIR / "test.parquet",
    )

    print(json.dumps(overlap, indent=4))

    if not overlap["passed"]:
        raise RuntimeError(
            "Official dataset splits contain overlapping IDs"
        )


if __name__ == "__main__":
    main()