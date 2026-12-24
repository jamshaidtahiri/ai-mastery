YT = [
(3, "the return of any flight",
 "Complete `discounted_return`: the sum of the rewards, the k-th multiplied by γᵏ (counting from 0).",
'''def discounted_return(rewards, gamma=GAMMA):
    return ...

print(discounted_return([STEP] * 5 + [PAD]), discounted_return([STEP] * 7 + [PAD]))''',
'''try:
    a = discounted_return([STEP] * 5 + [PAD]); b = discounted_return([STEP] * 7 + [PAD]); c = discounted_return([-1, CRASH])
    if abs(a - 1.8098) < 1e-4 and abs(b - (-(1 - 0.9 ** 7) / 0.1 + 0.9 ** 7 * 10)) < 1e-9 and abs(c - (-1 - 45)) < 1e-9:
        print(f"Right: {a:.2f} for the 6-move flight and {b:.2f} for the 8-move one. Two extra moves cost {a - b:.2f}; a crash two moves out costs about 46.")
    else:
        print(f"Not yet: got {a}. Return sum(gamma ** k * r for k, r in enumerate(rewards)).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with sum(gamma ** k * r for k, r in enumerate(rewards)).")''',
'''def discounted_return(rewards, gamma=GAMMA):
    return sum(gamma ** k * r for k, r in enumerate(rewards))'''),
(5, "one Bellman update by hand",
 "Write Q for one action without the helper: for each outcome, chance × (reward + γ × value there), with no value after a cell that ends the flight. Then check the cell below the gap in wind 0.2.",
'''def q_by_hand(V, s, ai, slip):
    total = 0.0
    for p, s2 in outcomes(s, ai, slip):
        future = 0.0 if ends(s2) else V[s2]
        total += ...                 # chance times (reward on arriving plus the discounted value there)
    return total

V2, pol2, _ = value_iteration(0.2)
print([round(q_by_hand(V2, (2, 2), a, 0.2), 2) for a in range(4)])''',
'''try:
    got = [round(q_by_hand(V2, (2, 2), a, 0.2), 2) for a in range(4)]
    if got == [round(Q(V2, (2, 2), a, 0.2), 2) for a in range(4)] and int(np.argmax(got)) == 1:
        print(f"Right: {got}. Right is the largest, so in this wind the drone turns away from the gap, as the page worked out.")
    else:
        print(f"Not yet: got {got}. total += p * (reward(s2) + GAMMA * future).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with p * (reward(s2) + GAMMA * future).")''',
'''def q_by_hand(V, s, ai, slip):
    total = 0.0
    for p, s2 in outcomes(s, ai, slip):
        future = 0.0 if ends(s2) else V[s2]
        total += p * (reward(s2) + GAMMA * future)
    return total'''),
(7, "follow the policy",
 "Complete `route`: from the start, keep taking the policy's action until the flight ends, or until the drone stays put or comes back to a cell (it is waiting).",
'''def route(policy, s=(3, 0), limit=30):
    path = [s]
    while not ends(s) and len(path) < limit:
        nxt = ...                    # the cell the policy's action leads to, ignoring wind
        if nxt in path:
            return path, "waits"
        path.append(nxt); s = nxt
    return path, "lands" if GRID[s[0]][s[1]] == "G" else "crashes"

print(route(value_iteration(0.0)[1]))''',
'''try:
    a = route(value_iteration(0.0)[1]); b = route(value_iteration(0.2)[1]); c = route(value_iteration(0.3)[1])
    if (len(a[0]) - 1, a[1]) == (6, "lands") and (len(b[0]) - 1, b[1]) == (8, "lands") and c[1] == "waits":
        print("Right: 6 moves in calm air, 8 round the edge in wind 0.2, and in wind 0.3 the drone flies up the edge and waits beside the pad for a gust.")
    else:
        print(f"Not yet: got {a[1]}, {b[1]}, {c[1]}. nxt = move(s, ACTS[policy[s]]).")
except (TypeError, ValueError, KeyError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with move(s, ACTS[policy[s]]).")''',
'''def route(policy, s=(3, 0), limit=30):
    path = [s]
    while not ends(s) and len(path) < limit:
        nxt = move(s, ACTS[policy[s]])
        if nxt in path:
            return path, "waits"
        path.append(nxt); s = nxt
    return path, "lands" if GRID[s[0]][s[1]] == "G" else "crashes"'''),
]
