YT = [
(3, "the supervisor's split",
 "Write `split(parts, n)`: cut the list `parts` into n groups that keep their order and differ in size by at most one, bigger groups first. `run_team` uses groups like these; yours must work for any n.",
'''def split(parts, n):
    groups = []
    ...
    return groups

print([len(g) for g in split(FLEET_JOB, 4)])''',
'''try:
    xs = list(range(18)); ok = True
    for n in range(1, 19):
        g = split(xs, n)
        sizes = [len(a) for a in g]
        ok = ok and len(g) == n and sum(g, []) == xs and max(sizes) - min(sizes) <= 1 and sizes == sorted(sizes, reverse=True)
    if ok:
        print(f"Right: 18 parts into 4 groups gives {[len(a) for a in split(xs, 4)]}. With an even split no worker keeps the others waiting, which matters because the team's time is its slowest worker's.")
    else:
        g = split(xs, 4); print(f"Not yet: split(range(18), 4) gave sizes {[len(a) for a in g]}; want [5, 5, 4, 4], in order. Hint: q, r = divmod(len(parts), n); the first r groups get q + 1.")
except (TypeError, ValueError):
    print("Not yet: return a list of n lists.")''',
'''def split(parts, n):
    groups = []
    q, r = divmod(len(parts), n)
    i = 0
    for k in range(n):
        size = q + (1 if k < r else 0)
        groups.append(parts[i:i + size])
        i += size
    return groups'''),
(5, "check a handoff",
 "Write `check_handoff(stage, value)`: after stage 1 the value must be a drone in `FLEET`; after stage 2, a model in `PARTS`. Return True or False. Then count how many of the 300 chain runs above had a bad handoff that this check would have stopped.",
'''def check_handoff(stage, value):
    if stage == 1:
        return ...
    if stage == 2:
        return ...
    return True

print(sum(not check_handoff(k + 1, r["answer"]) for c in c3 for k, r in enumerate(c["runs"][:2])), "bad handoffs caught")''',
'''try:
    cases = [(1, "d5", True), (1, "d7", False), (1, "about 100", False), (1, None, False), (2, "x500", True), (2, "f450", True), (2, "X500 drone", False), (2, 42, False)]
    if all(check_handoff(s, v) == want for s, v, want in cases):
        n = sum(not check_handoff(k + 1, r["answer"]) for c in c3 for k, r in enumerate(c["runs"][:2]))
        print(f"Right: {n} bad handoff{'s' if n != 1 else ''} stopped at the door. A wrong value that still looks valid, such as the wrong drone, passes; a check catches shape, not truth.")
    else:
        bad = [(s, v) for s, v, want in cases if check_handoff(s, v) != want]
        print(f"Not yet: wrong for {bad}. Stage 1: return value in FLEET; stage 2: return value in PARTS.")
except (TypeError, KeyError):
    print("Not yet: return True or False; `value in FLEET` works for any value.")''',
'''def check_handoff(stage, value):
    if stage == 1:
        return isinstance(value, str) and value in FLEET
    if stage == 2:
        return isinstance(value, str) and value in PARTS
    return True'''),
(9, "read the recording",
 "Write `said_by(lines, who)`: the list of what one agent said, in order, read from the recorder's JSON lines (each has `who`, `n` and `out`). Then print what worker 1 said in the failed run above.",
'''def said_by(lines, who):
    return [...]

for out in said_by(lines, "worker 1"): print(out)''',
'''try:
    want = {w: [json.loads(l)["out"] for l in lines if json.loads(l)["who"] == w] for w in {json.loads(l)["who"] for l in lines}}
    got = {w: said_by(lines, w) for w in want}
    if got == want and said_by(lines, "nobody") == []:
        print(f"Right: {len(want)} agents, {sum(len(v) for v in want.values())} calls in all. Replay is exactly this list played back, which is why a replayed run comes out the same step for step.")
    else:
        print("Not yet: for each line, d = json.loads(line); keep d['out'] when d['who'] == who, in the order of the lines.")
except (TypeError, KeyError, ValueError):
    print("Not yet: each line is a JSON string; json.loads it first.")''',
'''def said_by(lines, who):
    return [json.loads(l)["out"] for l in lines if json.loads(l)["who"] == who]'''),
]
