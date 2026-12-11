"""
RedVoltage data-contract checker.
Checks whether the simulation files in data/sample (or another supplied
directory) exist, can be read, and contain the required contract columns.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


# Required columns from the RedVoltage shared data contract.
CSV_FILES = {
    "objects.csv": [
        "object_id", "name", "norad_id", "group", "constellation",
        "is_synthetic", "source", "object_type", "rcs_size", "owner",
    ],
    "events.csv": [
        "event_id", "type", "obj_a", "obj_b", "t_sec",
        "true_miss_km", "delta_v_ms",
    ],
}

PARQUET_FILES = {
    "truth.parquet": [
        "t_sec", "object_id", "x_km", "y_km", "z_km",
        "vx_kms", "vy_kms", "vz_kms",
    ],
    "catalogue_pred.parquet": [
        "t_sec", "object_id", "x_km", "y_km", "z_km",
        "vx_kms", "vy_kms", "vz_kms",
    ],
    "observations.parquet": [
        "obs_id", "t_sec", "sensor", "x_km", "y_km", "z_km",
        "sigma_km", "is_clutter", "true_object_id",
    ],
    "lidar_candidates.parquet": [
        "slot_id", "t_sec", "object_id", "x_km", "y_km", "z_km",
        "sigma_km", "detected",
    ],
}


def check_columns(path, required, file_type):
    """Check that a CSV or Parquet file has the required columns."""
    if file_type == "CSV":
        actual = list(pd.read_csv(path, nrows=0).columns)
    else:
        actual = pq.ParquetFile(path).schema.names

    missing = [column for column in required if column not in actual]

    if missing:
        print(f"  FAIL - Missing columns: {', '.join(missing)}")
        print(f"  Found columns: {', '.join(actual)}")
        return False

    print(f"  PASS - All {len(required)} required columns found.")
    return True


def check_globe_feed(path):
    """Check the structure of the globe feed JSON file."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        print("  FAIL - JSON root must be an object.")
        return False

    if "objects" not in data or not isinstance(data["objects"], list):
        print("  FAIL - Expected an 'objects' list.")
        return False

    required_object_fields = {"id", "name", "group", "samples"}

    for index, obj in enumerate(data["objects"]):
        if not isinstance(obj, dict):
            print(f"  FAIL - Object at index {index} is not an object.")
            return False

        missing = required_object_fields - set(obj.keys())
        if missing:
            print(
                f"  FAIL - Object at index {index} is missing: "
                f"{', '.join(sorted(missing))}"
            )
            return False

        if not isinstance(obj["samples"], list):
            print(f"  FAIL - Object at index {index} has invalid samples.")
            return False

        for sample in obj["samples"]:
            if not isinstance(sample, list) or len(sample) != 4:
                print(
                    f"  FAIL - Object at index {index} has a sample "
                    "that does not contain [t_sec, lon_deg, lat_deg, alt_km]."
                )
                return False

    print(f"  PASS - Valid globe feed with {len(data['objects'])} objects.")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Check RedVoltage simulation data files."
    )
    parser.add_argument(
        "--data-dir",
        default="data/sample",
        help="Directory containing the data files (default: data/sample).",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    print("\n========================================")
    print(" REDVOLTAGE DATA CONTRACT CHECK")
    print("========================================")
    print(f"Directory: {data_dir.resolve()}\n")

    if not data_dir.is_dir():
        print("ERROR: Data directory does not exist.")
        sys.exit(1)

    passed = 0
    failed = 0

    checks = [
        (name, columns, "CSV")
        for name, columns in CSV_FILES.items()
    ] + [
        (name, columns, "PARQUET")
        for name, columns in PARQUET_FILES.items()
    ] + [
        ("space_env.csv", None, "SPACE_ENV"),
        ("globe_feed.json", None, "JSON"),
    ]

    for filename, columns, file_type in checks:
        path = data_dir / filename
        print(f"[{filename}]")

        if not path.is_file():
            print("  FAIL - File not found.")
            failed += 1
            continue

        try:
            if file_type in ("CSV", "PARQUET"):
                result = check_columns(path, columns, file_type)
            elif file_type == "SPACE_ENV":
                headers = list(pd.read_csv(path, nrows=0).columns)
                if headers:
                    print(
                        "  PASS - Readable CSV. "
                        f"Columns: {', '.join(headers)}"
                    )
                    result = True
                else:
                    print("  FAIL - CSV has no columns.")
                    result = False
            else:
                result = check_globe_feed(path)

            if result:
                passed += 1
            else:
                failed += 1

        except Exception as error:
            print(f"  FAIL - Could not read or validate file: {error}")
            failed += 1

        print()

    print("========================================")
    print(f"RESULT: {passed} passed, {failed} failed")
    print("========================================")

    if failed:
        print("Data contract check FAILED. Review the errors above.")
        sys.exit(1)

    print("All data contract checks PASSED.")


if __name__ == "__main__":
    main()
