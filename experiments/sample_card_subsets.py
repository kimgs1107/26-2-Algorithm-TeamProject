import itertools
import json
import random

SEED = 42
OUT_PATH = "experiments/카드_조합_실험계획.json"

# 확정된 카드 8장 풀 (data/cards/card_benefits.json의 카드ID와 동일)
CARD_POOL = [f"CARD{i:02d}" for i in range(1, 9)]

# 8C2~8C8 전체를 대상으로 하되, 가능한 조합 수가 목표치보다 많으면 무작위 추출
# 2~4장(현실적인 대학생 보유 범위)은 동일하게 20개씩, 5장 이상은 참고용으로 점점 적게, k=8은 전체 그대로
K_SAMPLE_COUNT = {2: 20, 3: 20, 4: 20, 5: 10, 6: 5, 7: 1, 8: 1}

def all_combos(pool, k):
    return list(itertools.combinations(pool, k))

def sample_subsets(pool, k, n_samples, rng):
    combos = all_combos(pool, k)
    if len(combos) <= n_samples:
        return [list(c) for c in combos]
    picked = rng.sample(combos, n_samples)
    return [list(c) for c in picked]

def build_plan(pool=CARD_POOL, k_sample_count=K_SAMPLE_COUNT, seed=SEED):
    rng = random.Random(seed)
    plan = {}
    for k, n_samples in sorted(k_sample_count.items()):
        plan[k] = sample_subsets(pool, k, n_samples, rng)
    return plan

if __name__ == "__main__":
    plan = build_plan()
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    total = 0
    for k, subsets in plan.items():
        print(f"k={k}: 조합 {len(subsets)}개 생성")
        total += len(subsets)
    print(f"총 조합 수: {total}")
    print(f"저장 완료: {OUT_PATH}")
