#!/usr/bin/env python3
import csv
import json
import statistics
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path("/home/zmh/FlexFair-reproduction")
OUTPUT_ROOT = PROJECT_ROOT / "official_env_full/output/public"
SUMMARY_ROOT = PROJECT_ROOT / "official_env_full/results/top20"
PAPER = {
    "FedAvg": {"dice": 0.867337304, "dice_sd": 0.008800292, "ea": 0.011901091, "ea_sd": 0.008819943},
    "FlexFair": {"dice": 0.884941943, "dice_sd": 0.004167768, "ea": 0.008695742, "ea_sd": 0.006563548},
}


def find_complete(root: Path) -> Path:
    candidates = []
    for path in root.rglob("global.csv"):
        try:
            line_count = sum(1 for line in path.open(encoding="utf-8") if line.strip())
        except OSError:
            continue
        if line_count >= 29 and (path.parent / "epoch_30_PREC.csv").is_file():
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No complete result under {root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load(path: Path, method: str, seed: int, weight: int):
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for epoch, values in enumerate(csv.reader(handle), start=2):
            if not values:
                continue
            overall, cvc, kvasir = map(float, values[:3])
            rows.append({
                "method": method, "seed": seed, "weight": weight, "epoch": epoch,
                "dice": overall, "cvc": cvc, "kvasir": kvasir,
                "ea": max(abs(cvc - overall), abs(kvasir - overall)),
                "site_gap": abs(cvc - kvasir), "source": str(path),
            })
    return rows


def top20(rows):
    return sorted(rows, key=lambda row: (-row["dice"], row["epoch"]))[:20]


def mean(values):
    return statistics.fmean(values)


def pop_sd(values):
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def write_csv(name, rows):
    path = SUMMARY_ROOT / name
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    selected_rows, per_seed, per_weight = [], [], []
    all_rows = {"FedAvg": {}, "FlexFair": {}}

    for seed in range(5):
        fed_path = find_complete(OUTPUT_ROOT / "fedavg" / f"s{seed}_w0")
        all_rows["FedAvg"][seed] = load(fed_path, "FedAvg", seed, 0)
        combined = []
        for weight in range(2, 11):
            path = find_complete(OUTPUT_ROOT / "flexfair" / f"s{seed}_w{weight}.0")
            combined.extend(load(path, "FlexFair", seed, weight))
        all_rows["FlexFair"][seed] = combined

    for method in ("FedAvg", "FlexFair"):
        for seed in range(5):
            selected = top20(all_rows[method][seed])
            for rank, row in enumerate(selected, start=1):
                selected_rows.append({"rank_within_seed": rank, **row})
            counts = Counter(row["weight"] for row in selected)
            per_seed.append({
                "method": method, "seed": seed,
                "candidate_count": len(all_rows[method][seed]), "selected_count": len(selected),
                "dice_mean": mean(row["dice"] for row in selected),
                "ea_mean": mean(row["ea"] for row in selected),
                "selected_weight_counts": json.dumps(dict(sorted(counts.items()))),
                "selected_epochs": " ".join(str(row["epoch"]) for row in selected),
            })

    for weight in range(2, 11):
        chosen = []
        for seed in range(5):
            chosen.extend(top20([row for row in all_rows["FlexFair"][seed] if row["weight"] == weight]))
        per_weight.append({
            "weight": weight, "selected_count": len(chosen),
            "dice_mean": mean(row["dice"] for row in chosen),
            "dice_population_sd": pop_sd([row["dice"] for row in chosen]),
            "ea_mean": mean(row["ea"] for row in chosen),
            "ea_population_sd": pop_sd([row["ea"] for row in chosen]),
        })

    summary = []
    for method in ("FedAvg", "FlexFair"):
        chosen = [row for row in selected_rows if row["method"] == method]
        dice, ea = [row["dice"] for row in chosen], [row["ea"] for row in chosen]
        counts = Counter(row["weight"] for row in chosen)
        paper = PAPER[method]
        summary.append({
            "method": method, "selected_count": len(chosen),
            "dice_mean": mean(dice), "dice_population_sd": pop_sd(dice),
            "ea_mean": mean(ea), "ea_population_sd": pop_sd(ea),
            "selected_weight_counts": json.dumps(dict(sorted(counts.items()))),
            "paper_dice_mean": paper["dice"], "paper_dice_sd": paper["dice_sd"],
            "paper_ea_mean": paper["ea"], "paper_ea_sd": paper["ea_sd"],
            "dice_delta_vs_paper": mean(dice) - paper["dice"],
            "ea_delta_vs_paper": mean(ea) - paper["ea"],
        })

    write_csv("official_env_top20_summary.csv", summary)
    write_csv("official_env_top20_per_seed.csv", per_seed)
    write_csv("official_env_top20_selected_rows.csv", selected_rows)
    write_csv("official_env_flexfair_per_weight_top20.csv", per_weight)
    payload = {
        "selection_rule": "For each seed, pool all checkpoints across lambda 2..10 for FlexFair, select the 20 largest Dice values, pool 100 selected values, and report mean plus population SD. FedAvg selects its top 20 checkpoints per seed.",
        "environment": "Python 3.9.25; torch 2.1.1+cu121; torchvision 0.16.1+cu121; numpy 1.26.4; opencv 4.8.1; albumentations 1.3.1; timm 0.9.11",
        "summary": summary, "per_seed": per_seed, "per_weight": per_weight,
    }
    (SUMMARY_ROOT / "official_env_top20_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
