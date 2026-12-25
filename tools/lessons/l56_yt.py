YT = [
(3, "nDCG from grades",
 "Write `ndcg_at(ranked, all_grades, k=5)`: `ranked` is the list of grades in result order, `all_grades` every grade above zero that exists in the collection. Check it on the worked example: ranked 1, 0, 2, 0, 1 with two 2s and three 1s in all.",
'''def ndcg_at(ranked, all_grades, k=5):
    dcg = ...                    # sum of (2**g - 1) / log2(rank + 1) over the first k results
    ideal = sorted(all_grades, reverse=True)[:k]
    idcg = ...                   # the same sum for the best possible order
    return dcg / idcg

print(round(ndcg_at([1, 0, 2, 0, 1], [2, 2, 1, 1, 1]), 3))''',
'''try:
    def _d(gs): return sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(gs))
    cases = [([1, 0, 2, 0, 1], [2, 2, 1, 1, 1], 5), ([2, 0, 0], [2], 3), ([0, 1, 2, 2], [2, 2, 1], 4)]
    ok = all(abs(ndcg_at(r, a, k) - _d(r[:k]) / _d(sorted(a, reverse=True)[:k])) < 1e-9 for r, a, k in cases)
    if ok:
        print(f"Right: {ndcg_at([1, 0, 2, 0, 1], [2, 2, 1, 1, 1]):.2f}, as in the worked example; the only answer at rank 1 scores 1.0.")
    else:
        print("Not yet. dcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ranked[:k])), and the same over ideal for idcg.")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first. dcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ranked[:k])).")''',
'''def ndcg_at(ranked, all_grades, k=5):
    dcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ranked[:k]))
    ideal = sorted(all_grades, reverse=True)[:k]
    idcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg'''),
(5, "an interval for LSA",
 "Write `interval(values, n=10000, seed=1)`: a 95% bootstrap interval for the mean of `values` (draw `len(values)` with repeats, n times, and take the 2.5% and 97.5% points). Use it on LSA's reciprocal ranks. Does LSA's interval overlap BM25's?",
'''def interval(values, n=10000, seed=1):
    rng = np.random.default_rng(seed); values = np.asarray(values)
    means = ...
    return ...

rl = [x["rr"] for x in per["LSA 128"]]
print(interval(rl))''',
'''try:
    rl = np.array([x["rr"] for x in per["LSA 128"]]); lo, hi = interval(rl)
    r2 = np.random.default_rng(1); m = [r2.choice(rl, len(rl)).mean() for _ in range(10000)]; wlo, whi = np.quantile(m, [0.025, 0.975])
    if abs(lo - wlo) < 1e-9 and abs(hi - whi) < 1e-9:
        print(f"Right: LSA's MRR {rl.mean():.3f}, interval {lo:.3f} to {hi:.3f}, against BM25's {R['bm25_mrr_ci'][0]:.3f} to {R['bm25_mrr_ci'][1]:.3f}. Overlapping intervals do not prove two systems are equal; the paired test is the sharper tool.")
    else:
        print(f"Not yet: got ({lo}, {hi}). means = [rng.choice(values, len(values)).mean() for _ in range(n)]; return tuple(np.quantile(means, [0.025, 0.975])).")
except (TypeError, ValueError):
    print("Not yet: run the cells above first. means = [rng.choice(values, len(values)).mean() for _ in range(n)]; return tuple(np.quantile(means, [0.025, 0.975])).")''',
'''def interval(values, n=10000, seed=1):
    rng = np.random.default_rng(seed); values = np.asarray(values)
    means = [rng.choice(values, len(values)).mean() for _ in range(n)]
    return tuple(np.quantile(means, [0.025, 0.975]))'''),
(7, "precision at k",
 "Write `precision_at(order, q, k)`: the share of the first `k` chunks in `order` that are relevant to question `q` (use `relevant(C[i], q, D_by)`). For the machine question, what is BM25's P@10 if a chunk only counts when judged?",
'''def precision_at(order, q, k):
    return ...

print(precision_at(order, q, 10))''',
'''try:
    ok = all(abs(precision_at(np.argsort(-bm.scores(x["question"])), x, k) - np.mean([relevant(C[i], x, D_by) for i in np.argsort(-bm.scores(x["question"]))[:k]])) < 1e-9 for x in Q[:10] for k in (1, 5, 10))
    if ok:
        named = np.mean(["2.10 GHz" in C[i]["text"] for i in order[:10]])
        print(f"Right: judged P@10 is {precision_at(order, q, 10):.1f} for the machine question, while {named:.0%} of the top ten really name the machine. The metric is only as good as the judgements.")
    else:
        print("Not yet. Return np.mean([relevant(C[i], q, D_by) for i in order[:k]]).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with np.mean([relevant(C[i], q, D_by) for i in order[:k]]).")''',
'''def precision_at(order, q, k):
    return float(np.mean([relevant(C[i], q, D_by) for i in order[:k]]))'''),
]
