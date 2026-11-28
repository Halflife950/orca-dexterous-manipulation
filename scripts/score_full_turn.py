"""Re-score supported palm-relative turns from archived 20 Hz postprocessing outputs."""
import csv
import io
import sys
from pathlib import Path

import numpy as np


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
BANKS = (999211, 999223, 999239)  # Order used by the challenge evaluator.
SEEDS = (990011, 990023, 990037)
OUTPUT = EVIDENCE / "z_fresh_endpoints.csv"


def supported_turns(series, degrees):
    twist, swing = series["angles"][:, :, :2].transpose(2, 0, 1)
    valid = (
        series["live"] & (series["bits"] != 0) & (swing <= 20)
        & ~np.logical_or.accumulate(series["shell"], axis=0)
        & ~np.logical_or.accumulate(swing >= 170, axis=0)
    )
    windows = np.lib.stride_tricks.sliding_window_view(valid & (twist >= degrees), 6, axis=0)
    return windows.all(axis=-1).any(axis=0)


def result_table():
    with (EVIDENCE / "z_trials.csv").open(newline="") as stream:
        trials = [r for r in csv.DictReader(stream) if r["cohort"] == "fresh" and r["horizon"] == "25"]
    expected_ids = [(b, slot) for b in BANKS for slot in range(64)]
    initial_poses = None
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["arm", "seed", "trials", "retained", "supported45_retained",
                     "supported45_repeated_retained", "supported360_retained"])
    for arm in ("baseline", "slip"):
        totals = np.zeros(5, dtype=int)
        for seed in SEEDS:
            rows = sorted((r for r in trials if r["arm"] == arm and int(r["seed"]) == seed),
                          key=lambda r: (int(r["bank"]), int(r["slot"])))
            if [(int(r["bank"]), int(r["slot"])) for r in rows] != expected_ids:
                raise ValueError(f"Unexpected fresh-start identifiers for {arm}/{seed}")
            path = EVIDENCE / "z_fresh_traces" / f"{arm}_{seed}.npz"
            if arm == "slip" and seed == 990037:
                path = EVIDENCE / "z_archived_contact_series.npz"
            with np.load(path, allow_pickle=False) as series:
                if series["live"].shape != (500, 192) or abs(float(series["dt"]) - 0.05) >= 0.0001:
                    raise ValueError(f"Unexpected sample grid in {path.name}")
                if initial_poses is None:
                    initial_poses = series["starts"]
                np.testing.assert_array_equal(initial_poses, series["starts"])
                passed45 = supported_turns(series, 45)
                passed360 = supported_turns(series, 360)
            np.testing.assert_array_equal(passed45, [int(r["supported45"]) for r in rows])
            retained = np.array([int(r["retained"]) for r in rows], dtype=bool)
            repeated = np.array([int(r["repeated"]) for r in rows], dtype=bool)
            joint = retained & passed45 & repeated
            np.testing.assert_array_equal(joint, [int(r["joint"]) for r in rows])
            counts = [len(rows), retained.sum(), (passed45 & retained).sum(),
                      joint.sum(), (passed360 & retained).sum()]
            writer.writerow([arm, seed, *counts])
            totals += counts
        writer.writerow([arm, "all", *totals])
    return output.getvalue()


if __name__ == "__main__":
    table = result_table()
    if sys.argv[1:] == ["--check"]:
        if OUTPUT.read_text() != table:
            raise SystemExit(f"Archived trajectories disagree with {OUTPUT.name}")
        print(f"Verified all six archived series against {OUTPUT.name}.")
    elif not sys.argv[1:]:
        sys.stdout.write(table)
    else:
        raise SystemExit("Usage: python3 scripts/score_full_turn.py [--check]")
