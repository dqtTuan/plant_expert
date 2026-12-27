"""Check an existing Windows ZIP extraction without extracting or changing anything."""

import argparse
import json
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def verify(archive: Path, extracted: Path) -> dict:
    expected = {}
    duplicates = Counter()
    conflicts = set()
    with ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            if entry.is_dir():
                continue
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or ".." in path.parts or any(":" in part or "\\" in part for part in path.parts):
                raise ValueError(f"Unsafe ZIP member: {entry.filename}")
            key = str(path).casefold()
            if key in expected:
                prior = expected[key][1]
                duplicates[key] += 1
                if (prior.file_size, prior.CRC) != (entry.file_size, entry.CRC):
                    conflicts.add(key)
            else:
                expected[key] = path, entry

    missing, mismatched = [], []
    verified = 0
    for key, (subpath, entry) in expected.items():
        if key in conflicts:
            continue
        image_path = extracted.joinpath(*subpath.parts)
        try:
            data = image_path.read_bytes()
        except FileNotFoundError:
            missing.append(str(subpath))
            continue
        if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
            mismatched.append(str(subpath))
        else:
            verified += 1
            if verified % 10000 == 0:
                print(f"Verified {verified:,}/{len(expected):,} unique paths", flush=True)

    return {
        "archive": str(archive.resolve()),
        "extraction_root": str(extracted.resolve()),
        "archive_file_entries": len(expected) + sum(duplicates.values()),
        "unique_windows_paths": len(expected),
        "duplicate_case_insensitive_entries": sum(duplicates.values()),
        "verified_size_and_crc32": verified,
        "missing": missing,
        "mismatched": mismatched,
        "conflicting_archive_entries": sorted(conflicts),
        "complete": verified == len(expected) and verified > 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("extracted", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = verify(args.archive, args.extracted)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {result['verified_size_and_crc32']:,}/{result['unique_windows_paths']:,} paths")
    raise SystemExit(0 if result["complete"] else 1)
