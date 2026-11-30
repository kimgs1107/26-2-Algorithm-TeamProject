import sys, csv, json, time
from pathlib import Path

# 이 스크립트는 프로젝트 저장소의 experiments/ 폴더 안에 위치하는 것을 기준으로 경로를 잡습니다.
SCRIPT_DIR = Path(__file__).resolve().parent          
ROOT = SCRIPT_DIR.parent                              
sys.path.insert(0, str(ROOT / "src" / "algorithms"))

import dp, greedy, branch_and_bound, genetic  # noqa: E402

with open(ROOT / "data/cards/card_benefits.json", encoding="utf-8") as f:
    benefit_db = json.load(f)
with open(SCRIPT_DIR / "카드_조합_실험계획.json", encoding="utf-8") as f:
    combo_plan = json.load(f)

# 고정 카드 조합: 기존 k=2 벤치마크의 첫번째 조합과 동일 (DP/분기한정법이 끝까지 성공할 가능성이 큰 조합)
FIXED_CARDS = combo_plan["2"][0]
print("fixed cards:", FIXED_CARDS, flush=True)

with open(ROOT / "data/synthetic/합성_결제내역_1000건.csv", encoding="utf-8-sig") as f:
    all_rows = list(csv.DictReader(f))
print("synthetic total rows:", len(all_rows), flush=True)

ALGOS = [
    ("Greedy", greedy.assign),
    ("DP", dp.assign),
    ("BranchBound", branch_and_bound.assign),
    ("GA", lambda t, c, b: genetic.assign(t, c, b, seed=7)),
]

N_VALUES = [50, 100, 200, 400, 700, 1000]

rows_out = []
t_start_all = time.perf_counter()
for n in N_VALUES:
    subset = all_rows[:n]
    print(f"=== N={n} ===", flush=True)
    for name, fn in ALGOS:
        t0 = time.perf_counter()
        status = "ok"
        total = None
        try:
            res = fn(subset, FIXED_CARDS, benefit_db)
            total = res["총혜택액"]
        except ValueError:
            status = "fail_safety_cap"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows_out.append({
            "n": n,
            "algo": name,
            "status": status,
            "total_benefit": total,
            "elapsed_ms": round(elapsed_ms, 3),
        })
        print(f"  {name}: {status}, {elapsed_ms:.1f}ms, benefit={total}", flush=True)

print(f"TOTAL ELAPSED: {time.perf_counter()-t_start_all:.1f}s", flush=True)

with open(SCRIPT_DIR / "size_results.json", "w", encoding="utf-8") as f:
    json.dump(rows_out, f, ensure_ascii=False, indent=2)

with open(SCRIPT_DIR / "size_results.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["n", "algo", "status", "total_benefit", "elapsed_ms"])
    writer.writeheader()
    writer.writerows(rows_out)

print(f"wrote {len(rows_out)} rows", flush=True)
