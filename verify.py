"""提出 ZIP の構造と、展開後の CSV の一致を検査する。"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

REFERENCE = "50af9484fa7a6743e44a84eb64c181103d35e10b4949ba6113f036a51b069665"


def verify(path, sample, exact=False):
    csv.field_size_limit(128 * 1024 * 1024)
    with open(sample, newline="") as f:
        ids = [row["id"] for row in csv.DictReader(f)]
    with ZipFile(path) as z:
        if z.namelist() != ["submission.csv"]:
            raise ValueError("The ZIP must contain only submission.csv")
        with z.open("submission.csv") as raw:
            rows = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
            if next(rows) != ["id", "curves"]:
                raise ValueError("Invalid CSV header")
            actual = []
            for key, curves in rows:
                if not curves.strip():
                    raise ValueError(f"Empty curves for {key}")
                actual.append(key)
        if actual != ids or len(set(actual)) != len(ids):
            raise ValueError("The IDs or their order do not match sample_submission.csv")
        digest = hashlib.sha256()
        with z.open("submission.csv") as raw:
            for block in iter(lambda: raw.read(1024 * 1024), b""):
                digest.update(block)
    match = digest.hexdigest() == REFERENCE
    print(f"{len(ids)} wells, SHA-256 {digest.hexdigest()}, reference match={match}")
    if exact and not match:
        raise ValueError("Does not match the original submission CSV")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    verify(args.zip, args.sample, args.exact)
