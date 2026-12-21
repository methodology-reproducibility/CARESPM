"""Recalculate the sensitivity results using Python's standard library."""
from pathlib import Path
import csv
from statistics import mean
from math import isclose

root = Path(__file__).resolve().parent

def read(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def main():
    summary = read("sensitivity_marginal_summary.csv")
    for stage, count in (("architecture", 32), ("detector", 19), ("weights", 13)):
        runs = read(f"checkpoint_{stage}.csv")
        keys = {tuple(r[k] for k in ("ConfigID", "Protocol", "Anomaly", "N_Normal",
                                    "N_Shock", "ContamRate", "Rep")) for r in runs}
        assert len(keys) == len(runs) == count * 96
        for row in summary:
            if row["Stage"] != stage:
                continue
            param = row["Component"]
            selected = [r for r in runs if float(r[param]) == float(row["Level"])
                        and (stage == "architecture" or r["VaryParam"] in (param, "baseline"))]
            assert len(selected) == (1536 if stage == "architecture" else 96)
            for metric in ("Precision", "Recall", "F1", "FPR", "AUROC"):
                v = mean(float(r[metric]) for r in selected)
                assert isclose(v, float(row[metric]), abs_tol=1e-10), (param, metric, v)
        print(stage, len(runs), "runs verified")
        if stage == "detector":
            base = [r for r in runs if r["VaryParam"] == "baseline"]
            for size in ("200", "500"):
                group = [r for r in base if r["N_Normal"] == size]
                print("Reference length", size, {m: round(mean(float(r[m]) for r in group), 4)
                                                 for m in ("F1", "Recall", "AUROC")})

if __name__ == "__main__":
    main()
