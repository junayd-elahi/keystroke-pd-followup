from collections import Counter
from io import BytesIO

import pandas as pd

from config import data_dir, keys_dir, user_dir

COLUMNS = ["User", "Date", "Time", "Hand", "Hold", "Direction", "Latency", "Flight"]


def main():
    users = {path.stem.removeprefix("User_") for path in user_dir.glob("*.txt")}
    files = sorted(keys_dir.glob("*.txt"))
    if not users or not files:
        raise FileNotFoundError("Check the Tappy data paths in src/config.py.")
    totals = Counter()
    per_row, per_file = Counter(), Counter()
    for path in files:
        raw = path.read_bytes()
        totals["files"] += 1
        if not raw:
            totals["empty_files"] += 1
            continue

        lines = raw.splitlines()
        totals["physical_lines"] += len(lines)
        totals["lines_with_nul"] += sum(b"\x00" in line for line in lines) if b"\x00" in raw else 0
        totals["unexpected_tab_structure"] += sum(
            line.count(b"\t") != 8 or not line.endswith(b"\t") for line in lines
        )
        df = pd.read_csv(BytesIO(raw), sep="\t", names=COLUMNS, header=None,
                         usecols=range(8), on_bad_lines="error", dtype=str)
        totals["strictly_parsed_rows"] += len(df)
        totals["files_with_count_difference"] += int(len(lines) != len(df))
        del lines, raw

        file_id = path.stem[:10]
        by_file = file_id in users
        by_row = df["User"].isin(users)
        other = df["User"].ne(file_id).fillna(True)
        totals["row_id_differs_from_filename"] += int(other.sum())
        totals["row_linked"] += int(by_row.sum())
        totals["filename_linked"] += len(df) if by_file else 0
        totals["filename_only"] += int((~by_row).sum()) if by_file else 0
        totals["row_only"] += 0 if by_file else int(by_row.sum())
        totals["both_link_but_disagree"] += int((by_row & other).sum()) if by_file else 0
        if by_file:
            totals["filename_only_with_matching_suffix"] += int(
                ((~by_row) & df["User"].str.endswith(file_id, na=False)).sum()
            )

        for field in ("Hold", "Latency", "Flight"):
            df[field] = pd.to_numeric(df[field], errors="coerce")
        valid = (df.Hold.gt(0) & df.Hold.le(5000) & df.Latency.gt(0) & df.Latency.le(10000)
                 & df.Flight.gt(-5000) & df.Flight.le(10000))
        per_row.update(df.loc[by_row & valid, "User"].value_counts().to_dict())
        if by_file:
            per_file[file_id] += int(valid.sum())
    kept = []
    for name, counts in [("row", per_row), ("filename", per_file)]:
        selected = {user for user, n in counts.items() if n >= 2000}
        kept.append(selected)
        totals[name + "_after_timing"] = sum(counts.values())
        totals[name + "_retained_events"] = sum(counts[u] for u in selected)
        totals[name + "_retained_accounts"] = len(selected)
    totals["different_retained_accounts"] = len(kept[0] ^ kept[1])
    result = pd.DataFrame(sorted(totals.items()), columns=["measure", "count"])
    print(result.to_string(index=False))
    data_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(data_dir / "linkage_check.csv", index=False)


if __name__ == "__main__":
    main()
