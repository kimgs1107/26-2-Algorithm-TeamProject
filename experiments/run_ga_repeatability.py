"""
유전 알고리즘 다중 시드(seed=0~9, 10회) 반복 일관성 검증 스크립트.

보고서 표 9(8개 시나리오 × 10시드 = 80회 실행)에 대한 재현 스크립트이며,
원본 실행 결과를 experiments/ga_repeatability_results.csv에 저장한다.
"""

import csv
import json
import statistics
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT / "src" / "algorithms"))

import greedy, genetic  # noqa: E402


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


ALL_8_CARDS = [f"CARD0{i}" for i in range(1, 9)]
SEEDS = list(range(10))

SCENARIOS = [
    ("실제 93건", ROOT / "data" / "real" / "실제결제내역_전처리.csv", ["CARD04", "CARD07"]),
    ("실제 93건", ROOT / "data" / "real" / "실제결제내역_전처리.csv", ["CARD02", "CARD07", "CARD08"]),
    ("실제 93건", ROOT / "data" / "real" / "실제결제내역_전처리.csv", ["CARD01", "CARD02", "CARD04", "CARD05"]),
    ("실제 93건", ROOT / "data" / "real" / "실제결제내역_전처리.csv", ALL_8_CARDS),
    ("합성 100건", ROOT / "data" / "synthetic" / "합성_결제내역_100건.csv", ["CARD01", "CARD02", "CARD05", "CARD08"]),
    ("합성 100건", ROOT / "data" / "synthetic" / "합성_결제내역_100건.csv", ALL_8_CARDS),
    ("합성 1,000건", ROOT / "data" / "synthetic" / "합성_결제내역_1000건.csv", ["CARD04", "CARD07"]),
    ("합성 1,000건", ROOT / "data" / "synthetic" / "합성_결제내역_1000건.csv", ALL_8_CARDS),
]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with open(ROOT / "data" / "cards" / "card_benefits.json", encoding="utf-8") as f:
        benefit_db = json.load(f)

    tx_cache: dict[Path, list[dict]] = {}
    rows_out: list[dict] = []

    print("=== GA Multi-Seed Repeatability (seed=0..9) ===", flush=True)
    for idx, (ds_name, ds_path, cards) in enumerate(SCENARIOS, start=1):
        if ds_path not in tx_cache:
            tx_cache[ds_path] = load_csv(ds_path)
        txs = tx_cache[ds_path]

        greedy_benefit = greedy.assign(txs, cards, benefit_db)["총혜택액"]
        benefits: list[int] = []
        times_ms: list[float] = []

        for seed in SEEDS:
            t0 = time.perf_counter()
            res = genetic.assign(txs, cards, benefit_db, seed=seed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ga_benefit = int(res["총혜택액"])

            benefits.append(ga_benefit)
            times_ms.append(elapsed_ms)
            rows_out.append({
                "scenario_idx": idx,
                "dataset": ds_name,
                "k": len(cards),
                "cards": "+".join(cards),
                "greedy_benefit": int(greedy_benefit),
                "seed": seed,
                "ga_benefit": ga_benefit,
                "elapsed_ms": round(elapsed_ms, 3),
            })

        mean_val = statistics.mean(benefits)
        sd_val = statistics.stdev(benefits)
        cv_pct = (sd_val / mean_val * 100.0) if mean_val else 0.0
        avg_ms = statistics.mean(times_ms)
        print(
            f"[{idx}] {ds_name} | k={len(cards)} ({'+'.join(cards)}) | "
            f"greedy={greedy_benefit:,}원 | mean={mean_val:,.1f}원 | "
            f"sd={sd_val:,.1f}원 ({cv_pct:.2f}%) | "
            f"range={min(benefits):,}~{max(benefits):,}원 | avg_time={avg_ms:,.1f}ms",
            flush=True,
        )

    out_csv = SCRIPT_DIR / "ga_repeatability_results.csv"
    fieldnames = [
        "scenario_idx",
        "dataset",
        "k",
        "cards",
        "greedy_benefit",
        "seed",
        "ga_benefit",
        "elapsed_ms",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"wrote {len(rows_out)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
