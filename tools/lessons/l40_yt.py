YT = [
(1, "one update by hand",
 "Complete `td_update`: move the old value a step of size α towards the target, reward plus γ times the best next value (no next value when the flight ended).",
'''def td_update(old, r, best_next, alpha=0.1, gamma=GAMMA, done=False):
    target = r if done else r + gamma * best_next
    return ...                       # old plus alpha times (target minus old)

print(td_update(-4.0, -1, -5.0), td_update(2.0, 10, 0.0, done=True))''',
'''try:
    a = td_update(-4.0, -1, -5.0); b = td_update(2.0, 10, 0.0, done=True); c = td_update(0.0, -1, 0.0, alpha=1.0)
    if abs(a - (-4.15)) < 1e-9 and abs(b - 2.8) < 1e-9 and abs(c - (-1.0)) < 1e-9:
        print("Right: -4.15, as on the page. A landing (+10) pulls an old 2.0 up to 2.8; with α = 1 the old value is replaced by the target outright.")
    else:
        print(f"Not yet: got {a}, expected -4.15. Return old + alpha * (target - old).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with old + alpha * (target - old).")''',
'''def td_update(old, r, best_next, alpha=0.1, gamma=GAMMA, done=False):
    target = r if done else r + gamma * best_next
    return old + alpha * (target - old)'''),
(3, "explore or exploit",
 "Complete `pick`: with chance ε a random action from 0 to 3, otherwise the action with the largest Q in that state.",
'''def pick(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    return ...                       # the action with the largest Q[(s, a)]

Qtest = {((0, 0), a): v for a, v in enumerate([0.1, 0.7, -0.3, 0.2])}
rng = np.random.default_rng(0)
print([pick(Qtest, (0, 0), 0.0, rng) for _ in range(5)], sorted(set(pick(Qtest, (0, 0), 1.0, rng) for _ in range(200))))''',
'''try:
    rng = np.random.default_rng(0)
    greedy = [pick(Qtest, (0, 0), 0.0, rng) for _ in range(5)]; rand = sorted(set(pick(Qtest, (0, 0), 1.0, rng) for _ in range(200)))
    share = np.mean([pick(Qtest, (0, 0), 0.2, rng) == 1 for _ in range(4000)])
    if greedy == [1] * 5 and rand == [0, 1, 2, 3] and abs(share - 0.85) < 0.03:
        print(f"Right: always action 1 with ε = 0, every action with ε = 1, and with ε = 0.2 the best action {share:.0%} of the time (0.8 + 0.2 / 4 = 85%).")
    else:
        print(f"Not yet: with ε = 0 got {greedy}. Return int(np.argmax([Q[(s, a)] for a in range(4)])).")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with int(np.argmax([Q[(s, a)] for a in range(4)])).")''',
'''def pick(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    return int(np.argmax([Q[(s, a)] for a in range(4)]))'''),
(5, "a better hand rule?",
 "The hand rule aims for a sinking speed. Write `cautious_rule`, which aims for half that speed, and measure it. Is slower always safer?",
'''def cautious_rule(s):
    h, v = s
    target = ...                     # half of the hand rule's target speed
    return 2 if v < target - 0.25 else 0 if v > target + 0.25 else 1

print("cautious rule: soft, steps, return =", evaluate(cautious_rule))''',
'''try:
    soft, steps, ret = evaluate(cautious_rule); soft0, steps0, _ = evaluate(rule)
    if steps > steps0 + 5 and soft > 0.9:
        print(f"Right: {soft:.1%} soft in {steps:.0f} steps, against {soft0:.1%} in {steps0:.0f} for the hand rule. Slower lands as softly but costs battery; the reward has to say which matters more.")
    else:
        print(f"Not yet: got {soft:.1%} soft in {steps:.0f} steps. target = -min(3.0, max(0.5, 0.6 * np.sqrt(2 * 2.0 * max(h, 0)))) / 2.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. target = -min(3.0, max(0.5, 0.6 * np.sqrt(2 * 2.0 * max(h, 0)))) / 2.")''',
'''def cautious_rule(s):
    h, v = s
    target = -min(3.0, max(0.5, 0.6 * np.sqrt(2 * 2.0 * max(h, 0)))) / 2
    return 2 if v < target - 0.25 else 0 if v > target + 0.25 else 1'''),
]
