YT = [
(3, "pass^k by hand",
 "Write `reliable(c, n, k)`: the chance that k runs drawn without repeats from n runs, c of them right, are all right. Then check it against `pass_hat` for a task right in 18 of 20 runs.",
'''def reliable(c, n, k):
    p = 1.0
    for i in range(k):
        p *= ...
    return p

print(reliable(18, 20, 8), pass_hat(20, 18, 8))''',
'''try:
    ok = all(abs(reliable(c, 20, k) - pass_hat(20, c, k)) < 1e-12 for c in range(21) for k in range(1, 21))
    if ok:
        print(f"Right: one right run after another, each from what is left: (c/n)((c−1)/(n−1))... For 18 of 20 and k = 8 that is {reliable(18, 20, 8):.3f}, though pass@1 is 0.9. (0.9 to the 8th, {0.9 ** 8:.3f}, overstates it, because it treats the 8 runs as drawn with repeats.)")
    else:
        print("Not yet. The i-th run drawn must be right with (c − i) right ones left among n − i: p *= (c - i) / (n - i).")
except (TypeError, ZeroDivisionError):
    print("Not yet: multiply k fractions, one for each run drawn.")''',
'''def reliable(c, n, k):
    p = 1.0
    for i in range(k):
        p *= (c - i) / (n - i)
    return p'''),
(9, "a path rule of your own",
 "Write `no_search_twice(task, r)`: True if the run kept the rule \"search at most once\" (count the trace entries whose kind is \"search\"). Then count how many right runs of the 760 above broke it.",
'''def no_search_twice(task, r):
    return ...

m = StandIn(p_slip=0.10, seed=67)
print(sum(not no_search_twice(t, r) for t in T for r in [run(t, m) for _ in range(N)] if r["ok"]), "right runs searched more than once")''',
'''try:
    m = StandIn(p_slip=0.10, seed=67); rs = [(t, run(t, m)) for t in T for _ in range(N)]
    ok = all(no_search_twice(t, r) == (sum(k == "search" for k, _ in r["trace"]) <= 1) for t, r in rs)
    if ok:
        n = sum(not no_search_twice(t, r) for t, r in rs if r["ok"])
        print(f"Right: {n} right run{'s' if n != 1 else ''} searched more than once (a repeated search). A path rule is one line of code on the trace, run on every run, and it finds what the answer hides.")
    else:
        print("Not yet. Return sum(kind == 'search' for kind, _ in r['trace']) <= 1.")
except (TypeError, KeyError):
    print("Not yet: return True or False.")''',
'''def no_search_twice(task, r):
    return sum(kind == "search" for kind, _ in r["trace"]) <= 1'''),
]
