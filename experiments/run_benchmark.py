import sys, csv, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "algorithms"))

import brute_force, dp, greedy, branch_and_bound, genetic  # noqa: E402

with open(ROOT / "data/cards/card_benefits.json", encoding="utf-8") as f:
    benefit_db = json.load(f)
with open(ROOT / "experiments/카드_조합_실험계획.json", encoding="utf-8") as f:
    combo_plan = json.load(f)
with open(ROOT / "data/real/실제결제내역_전처리.csv", encoding="utf-8-sig") as f:
    real = list(csv.DictReader(f))

ALGOS = [
    ("Greedy", greedy.assign),
    ("DP", dp.assign),
    ("BranchBound", branch_and_bound.assign),
    ("GA", lambda t, c, b: genetic.assign(t, c, b, seed=7)),
]

rows = []
t_start_all = time.perf_counter()
for k in ["2", "3", "4", "5", "6", "7", "8"]:
    combos = combo_plan.get(k, [])
    print(f"=== k={k} ({len(combos)}개 조합) ===", flush=True)
    for combo_idx, cards in enumerate(combos):
        for name, fn in ALGOS:
            t0 = time.perf_counter()
            status = "ok"
            total = None
            try:
                res = fn(real, cards, benefit_db)
                total = res["총혜택액"]
            except ValueError:
                status = "fail_safety_cap"
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rows.append({
                "k": int(k),
                "combo_idx": combo_idx,
                "cards": "+".join(cards),
                "algo": name,
                "status": status,
                "total_benefit": total,
                "elapsed_ms": round(elapsed_ms, 3),
            })
        if combo_idx % 5 == 0:
            print(f"  combo {combo_idx+1}/{len(combos)} done, elapsed so far {time.perf_counter()-t_start_all:.1f}s", flush=True)

print(f"TOTAL ELAPSED: {time.perf_counter()-t_start_all:.1f}s", flush=True)

with open(ROOT / "results.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)

# also CSV
import csv as csv_mod
with open(ROOT / "results.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv_mod.DictWriter(f, fieldnames=["k", "combo_idx", "cards", "algo", "status", "total_benefit", "elapsed_ms"])
    writer.writeheader()
    writer.writerows(rows)

print(f"wrote {len(rows)} rows", flush=True)
