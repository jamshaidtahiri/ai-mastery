YT = [
(3, "the hardest field first",
 "Write `hard_order(C)`: the fields sorted so that the one with most to lose comes first. A field's loss is its second-lowest cost minus its lowest, over all drones (column f of C). Then run contract net in that order on the example fleet.",
'''def hard_order(C):
    n = len(C)
    loss = {}
    for f in range(n):
        col = sorted(C[d][f] for d in range(n))
        loss[f] = ...
    return sorted(range(n), key=lambda f: -loss[f])

C = instance(random.Random(3))
print(hard_order(C), round(contract_net(C, hard_order(C))[0], 1), "against", round(contract_net(C)[0], 1), "in order; best", round(best(C), 1))''',
'''try:
    rr = random.Random(7); ok = True
    for _ in range(50):
        Cx = instance(rr)
        want = sorted(range(6), key=lambda f: -(sorted(Cx[d][f] for d in range(6))[1] - min(Cx[d][f] for d in range(6))))
        ok = ok and hard_order(Cx) == want
    if ok:
        C = instance(random.Random(3))
        h, o = contract_net(C, hard_order(C))[0], contract_net(C)[0]
        print(f"Right. On the example fleet the hard order costs {h:.1f} against {o:.1f} in plain order, {'better' if h < o else 'worse'} this time. Over 1,000 fleets it cut the average gap from 9.7% to 6.3%: a better rule on average is not better every time, which is why the lesson measures many fleets.")
    else:
        print("Not yet. loss[f] = col[1] - col[0]: second-lowest minus lowest cost for that field.")
except (TypeError, IndexError):
    print("Not yet: give loss[f] a number.")''',
'''def hard_order(C):
    n = len(C)
    loss = {}
    for f in range(n):
        col = sorted(C[d][f] for d in range(n))
        loss[f] = col[1] - col[0]
    return sorted(range(n), key=lambda f: -loss[f])'''),
(5, "run a Vickrey round",
 "Write `vickrey(bids)` for a reverse auction: `bids` maps each drone to its bid; return the winner (lowest bid) and what it is paid (the second-lowest bid). Ties go to the drone whose name sorts first.",
'''def vickrey(bids):
    order = sorted(bids, key=lambda d: (bids[d], d))
    winner = ...
    paid = ...
    return winner, paid

print(vickrey({"d1": 14.0, "d2": 11.5, "d3": 12.25, "d4": 19.0}))''',
'''try:
    cases = [({"d1": 14.0, "d2": 11.5, "d3": 12.25, "d4": 19.0}, ("d2", 12.25)), ({"a": 5, "b": 5}, ("a", 5)), ({"x": 3.0, "y": 9.0}, ("x", 9.0))]
    if all(tuple(vickrey(b)) == w for b, w in cases):
        print("Right: d2 wins at its bid of 11.5 but is paid 12.25, the next-lowest. Had d2 bid 12.0 or 10.0 it would still be paid 12.25, so it gains nothing by misreporting its cost.")
    else:
        print(f"Not yet: vickrey of the demo gave {vickrey(cases[0][0])}; want ('d2', 12.25). winner = order[0], paid = bids[order[1]].")
except (TypeError, IndexError, KeyError):
    print("Not yet: return a pair, the winner's name and the second-lowest bid.")''',
'''def vickrey(bids):
    order = sorted(bids, key=lambda d: (bids[d], d))
    winner = order[0]
    paid = bids[order[1]]
    return winner, paid'''),
(7, "count only known voters",
 "Write `tally(votes, known)`: `votes` is a list of (agent, answer) pairs; count only agents in the set `known`, and only each agent's first vote. Return the answer with most votes, or None on a tie. This is the defence against fake voters.",
'''def tally(votes, known):
    counted = {}
    for agent, answer in votes:
        ...
    counts = {}
    for answer in counted.values():
        counts[answer] = counts.get(answer, 0) + 1
    if not counts: return None
    top = max(counts.values())
    winners = [a for a in counts if counts[a] == top]
    return winners[0] if len(winners) == 1 else None

known = {"a1", "a2", "a3", "a4", "a5"}
votes = [("a1", "d5"), ("a2", "d5"), ("a3", "d2"), ("fake1", "d2"), ("fake2", "d2"), ("a3", "d2"), ("a4", "d5")]
print(tally(votes, known))''',
'''try:
    known = {"a1", "a2", "a3", "a4", "a5"}
    v1 = [("a1", "d5"), ("a2", "d5"), ("a3", "d2"), ("fake1", "d2"), ("fake2", "d2"), ("a3", "d2"), ("a4", "d5")]
    v2 = [("a1", "x"), ("a2", "y")]; v3 = [("a1", "x"), ("a1", "y"), ("a2", "y")]; v4 = [("z", "x")]
    if tally(v1, known) == "d5" and tally(v2, known) is None and tally(v3, known) is None and tally(v4, known) is None:
        print("Right: the fakes and a3's second vote are not counted, so d5 wins 3 to 1. Counted naively, d2 would have won 4 to 3. In a real system 'known' means the agent's signature checks out (Lesson 70), not just its name.")
    else:
        print(f"Not yet: tally of the demo gave {tally(v1, known)!r}; want 'd5'. Inside the loop: if agent in known and agent not in counted: counted[agent] = answer.")
except (TypeError, KeyError):
    print("Not yet: fill the loop so counted maps each known agent to its first answer.")''',
'''def tally(votes, known):
    counted = {}
    for agent, answer in votes:
        if agent in known and agent not in counted:
            counted[agent] = answer
    counts = {}
    for answer in counted.values():
        counts[answer] = counts.get(answer, 0) + 1
    if not counts: return None
    top = max(counts.values())
    winners = [a for a in counts if counts[a] == top]
    return winners[0] if len(winners) == 1 else None'''),
]
