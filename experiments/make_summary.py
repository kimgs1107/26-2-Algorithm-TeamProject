import csv
from collections import defaultdict

rows = list(csv.DictReader(open("/home/claude/benchmark/results.csv", encoding="utf-8")))

ALGOS = ["Greedy", "DP", "BranchBound", "GA"]

# combo_idx 단위로 그룹핑해서 "해당 조합 내 최고값" 계산
by_combo = defaultdict(dict)  # (k, combo_idx) -> {algo: row}
for r in rows:
    key = (r["k"], r["combo_idx"])
    by_combo[key][r["algo"]] = r

accuracy = defaultdict(list)  # (k, algo) -> [pct, ...]
for key, algos in by_combo.items():
    oks = [float(algos[a]["total_benefit"]) for a in ALGOS if a in algos and algos[a]["status"] == "ok"]
    if not oks:
        continue
    best = max(oks)
    if best <= 0:
        continue
    for a in ALGOS:
        if a in algos and algos[a]["status"] == "ok":
            pct = float(algos[a]["total_benefit"]) / best * 100.0
            accuracy[(algos[a]["k"], a)].append(pct)

ms_all = defaultdict(list)       # (k, algo) -> [elapsed_ms, ...] (all rows)
ms_success = defaultdict(list)   # (k, algo) -> [elapsed_ms, ...] (ok rows only)
n_total = defaultdict(int)
n_ok = defaultdict(int)

for r in rows:
    k, algo = r["k"], r["algo"]
    n_total[(k, algo)] += 1
    ms_all[(k, algo)].append(float(r["elapsed_ms"]))
    if r["status"] == "ok":
        n_ok[(k, algo)] += 1
        ms_success[(k, algo)].append(float(r["elapsed_ms"]))

ks = sorted(set(r["k"] for r in rows), key=int)

out_rows = []
for k in ks:
    for algo in ALGOS:
        key = (k, algo)
        n = n_total.get(key, 0)
        if n == 0:
            continue
        success_rate = n_ok.get(key, 0) / n * 100.0
        acc_list = accuracy.get(key, [])
        avg_accuracy = round(sum(acc_list) / len(acc_list), 2) if acc_list else ""
        avg_all = round(sum(ms_all[key]) / len(ms_all[key]), 2)
        succ_list = ms_success.get(key, [])
        avg_succ = round(sum(succ_list) / len(succ_list), 2) if succ_list else ""
        out_rows.append({
            "k": k, "algo": algo, "n": n,
            "success_rate_pct": round(success_rate, 1),
            "avg_accuracy_pct": avg_accuracy,
            "avg_ms_all": avg_all,
            "avg_ms_success_only": avg_succ,
        })

with open("/home/claude/benchmark/summary.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["k", "algo", "n", "success_rate_pct", "avg_accuracy_pct", "avg_ms_all", "avg_ms_success_only"])
    w.writeheader()
    w.writerows(out_rows)

print(f"wrote {len(out_rows)} summary rows")
for r in out_rows:
    print(r)
