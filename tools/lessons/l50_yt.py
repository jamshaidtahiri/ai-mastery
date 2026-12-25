YT = [
(1, "PID gains in the network's units",
 "The policy's thrust is measured in hover thrusts (1.2 kg × 9.81 = 11.77 N) and its inputs are divided by 2. Write `to_hover_units(kp, ki, kd)`, turning gains in newtons per metre into these units: multiply each by 2 and divide by the hover thrust.",
'''def to_hover_units(kp, ki, kd):
    hover = 1.2 * GR
    return ...                        # a tuple of three numbers

print([round(g, 2) for g in to_hover_units(10, 6, 6)])''',
'''try:
    g = to_hover_units(10, 6, 6)
    if np.allclose(g, [10 * 2 / (1.2 * GR), 6 * 2 / (1.2 * GR), 6 * 2 / (1.2 * GR)]):
        print(f"Right: {g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f}, the (1.7, 1.0, 1.0) the notebook uses for Lesson 46's PID.")
    else:
        print("Not yet: got", g, ". Return tuple(x * 2 / hover for x in (kp, ki, kd)).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with tuple(x * 2 / hover for x in (kp, ki, kd)).")''',
'''def to_hover_units(kp, ki, kd):
    hover = 1.2 * GR
    return tuple(x * 2 / hover for x in (kp, ki, kd))'''),
(5, "draw a batch of drones",
 "Write `sample_drones(rng, B)`: a dict of arrays, each of length B, with `mass` uniform from 0.9 to 1.5 kg, `lag` from 0.03 to 0.12 s, `noise` from 0 to 0.05 m and `delay` a whole number from 0 to 2 (control steps of 20 ms). Then fly the varied network on them.",
'''def sample_drones(rng, B):
    return dict(mass=..., lag=..., noise=..., delay=...)

d = sample_drones(np.random.default_rng(3), 64)
print({k: (round(float(v.min()), 3), round(float(v.max()), 3)) for k, v in d.items()})''',
'''try:
    d = sample_drones(np.random.default_rng(3), 500)
    ok = all(len(d[k]) == 500 for k in ("mass", "lag", "noise", "delay"))
    ok = ok and 0.9 <= d["mass"].min() and d["mass"].max() <= 1.5 and 0.03 <= d["lag"].min() and d["lag"].max() <= 0.12
    ok = ok and 0 <= d["noise"].min() and d["noise"].max() <= 0.05 and set(np.unique(d["delay"]).tolist()) == {0, 1, 2}
    if ok:
        out = rollout(mlp_batch, np.tile(theta_varied, (64, 1)), 64, np.random.default_rng(0), **sample_drones(np.random.default_rng(4), 64))
        print(f"Right. On 64 random drones the varied network's worst holding error is {out['hold_rms'].max():.3f} m.")
    else:
        print("Not yet. Use rng.uniform(0.9, 1.5, B), rng.uniform(0.03, 0.12, B), rng.uniform(0, 0.05, B) and rng.integers(0, 3, B).")
except (TypeError, ValueError, KeyError, AttributeError):
    print("Not yet: run the cell above first. Use rng.uniform(0.9, 1.5, B), rng.uniform(0.03, 0.12, B), rng.uniform(0, 0.05, B) and rng.integers(0, 3, B).")''',
'''def sample_drones(rng, B):
    return dict(mass=rng.uniform(0.9, 1.5, B), lag=rng.uniform(0.03, 0.12, B),
                noise=rng.uniform(0, 0.05, B), delay=rng.integers(0, 3, B))'''),
(7, "the worst case",
 "An engineer often cares less about the average than about the worst. Write `worst(policy, params)`: the largest holding error over all the test drones in `TESTS`, using `hold`. Which controller has the smallest worst case?",
'''def worst(policy, params):
    return ...

print(round(worst(pid_policy, (1.7, 1.0, 1.0)), 3), round(worst(mlp, theta_perfect), 3), round(worst(mlp, theta_varied), 3))''',
'''try:
    w = [worst(pid_policy, (1.7, 1.0, 1.0)), worst(mlp, theta_perfect), worst(mlp, theta_varied)]
    want = [max(hold(p, q, **kw) for kw in TESTS.values()) for p, q in ((pid_policy, (1.7, 1.0, 1.0)), (mlp, theta_perfect), (mlp, theta_varied))]
    if np.allclose(w, want):
        names = ["the PID", "the perfect-sim network", "the varied network"]
        print(f"Right: worst cases {w[0]:.3f}, {w[1]:.3f} and {w[2]:.3f} m. The smallest belongs to {names[int(np.argmin(w))]}, the slowest climber: the best average and the best worst case are different questions.")
    else:
        print("Not yet. Return max(hold(policy, params, **kw) for kw in TESTS.values()).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with max(hold(policy, params, **kw) for kw in TESTS.values()).")''',
'''def worst(policy, params):
    return max(hold(policy, params, **kw) for kw in TESTS.values())'''),
]
