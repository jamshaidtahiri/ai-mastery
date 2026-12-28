YT = [
(3, "a check for comparisons",
 "`supported` accepts a drone name for a comparison if the task names it and any log was read. That still lets a wrong pick through. Write `compare_supported(task, answer, results)` for a comparison of hours: the answer must be the drone whose hours result is larger. The task's two drones are the words that look like d1 to d6, in order, and `results` holds their two hours in the same order.",
'''import re
def compare_supported(task, answer, results):
    a, b = re.findall(r"\\bd[1-6]\\b", task["text"])
    return ...

t = TASK["cmp-d1d2"]; print(compare_supported(t, "d2", [212.5, 388.0]), compare_supported(t, "d1", [212.5, 388.0]))''',
'''try:
    ok = True
    for t in [t for t in T if t["kind"] == "compare"]:
        a, b = re.findall(r"\\bd[1-6]\\b", t["text"]); res = [FLEET[a]["hours"], FLEET[b]["hours"]]
        ok = ok and compare_supported(t, t["truth"], res) is True and compare_supported(t, b if t["truth"] == a else a, res) is False
    ok = ok and compare_supported(TASK["cmp-d1d2"], "d1", [212.5]) is False
    if ok:
        print("Right: the check now knows what the answer must be, not only where it may come from. The narrower a check, the more it catches; the price is writing one for each kind of task.")
    else:
        print("Not yet. If len(results) < 2 return False; otherwise return answer == (a if results[0] > results[1] else b).")
except (TypeError, ValueError, KeyError):
    print("Not yet: return True or False, and False when fewer than two results came back.")''',
'''import re
def compare_supported(task, answer, results):
    a, b = re.findall(r"\\bd[1-6]\\b", task["text"])
    if len(results) < 2: return False
    return answer == (a if results[0] > results[1] else b)'''),
(9, "choose the thresholds",
 "Write `best_thresholds(grid)`: try every (upper, lower) pair in the grid with lower ≤ upper, run the three actions on all 60 questions, and return the pair with the most answers in the context, breaking ties by fewer words. Use `run_q(i, \"three actions\")` after setting the globals `UP` and `LOW`.",
'''def best_thresholds(grid):
    return ...

print(best_thresholds([0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))''',
'''try:
    got = best_thresholds([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    def total(u, l):
        global UP, LOW; UP, LOW = u, l; rs = [run_q(i, "three actions") for i in range(len(Q))]; return sum(r["right"] for r in rs), -sum(r["words"] for r in rs)
    want = max(((u, l) for u in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8] for l in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8] if l <= u), key=lambda p: total(*p))
    if tuple(got) == want or total(*got) == total(*want):
        r, w = total(*got); print(f"Right: {tuple(got)} puts the answer in the context for {r} of 60 at {-w / 60:.0f} words. Chosen on the same 60 questions it is measured on, so expect less on new ones: keep some questions aside for choosing.")
    else:
        print("Not yet. Loop over u in grid and l in grid with l <= u; set UP, LOW; score = (answers found, minus total words); keep the best pair.")
    UP, LOW = 0.6, 0.4
except (TypeError, ValueError):
    print("Not yet: return a pair (upper, lower).")''',
'''def best_thresholds(grid):
    global UP, LOW
    best, pick = None, None
    for u in grid:
        for l in grid:
            if l > u: continue
            UP, LOW = u, l; rs = [run_q(i, "three actions") for i in range(len(Q))]
            key = (sum(r["right"] for r in rs), -sum(r["words"] for r in rs))
            if best is None or key > best: best, pick = key, (u, l)
    UP, LOW = 0.6, 0.4
    return pick'''),
]
