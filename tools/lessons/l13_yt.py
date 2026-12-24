YT = [
(1, "where the chain will be",
 "Complete `after_minutes`: the chances of calm and windy after n minutes, starting from `p0`. Each minute multiplies by A.",
'''def after_minutes(p0, A, n):
    p = np.asarray(p0, float)
    for _ in range(n):
        p = ...
    return p

print(after_minutes([1, 0], A, 2))''',
'''try:
    a = np.asarray(after_minutes([1, 0], A, 2), float); b = np.asarray(after_minutes([0, 1], A, 60), float)
    if np.allclose(a, np.array([1, 0]) @ np.linalg.matrix_power(A, 2)) and np.allclose(b, [0.6, 0.4], atol=1e-6):
        print(f"Right: {a.round(4)} after 2 minutes. Started windy, after an hour it is {b.round(4)}: the same long-run mix whatever the start.")
    else:
        print(f"Not yet: got {a}. p = p @ A.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with p @ A.")''',
'''def after_minutes(p0, A, n):
    p = np.asarray(p0, float)
    for _ in range(n):
        p = p @ A
    return p'''),
(3, "one filtering step",
 "Write one step of the forward algorithm: predict with A, weight by how likely the new reading is in each state, then rescale to add up to 1.",
'''def filter_step(belief, A, E, reading):
    pred = belief @ A
    u = ...                          # pred times the chance of this reading in each state
    return u / u.sum()

print(filter_step(filtered[0], A, E, obs[1]))''',
'''try:
    out = np.asarray(filter_step(filtered[0], A, E, obs[1]), float)
    if np.allclose(out, filtered[1]) and np.allclose(filter_step(np.array([0.5, 0.5]), np.eye(2), E, 1), [0.2 / 0.9, 0.7 / 0.9]):
        print(f"Right: {out.round(4)}, the same as minute 2 above. A drone's state estimator runs this predict-then-correct loop on every sensor reading.")
    else:
        print(f"Not yet: got {out}, expected {filtered[1].round(4)}. u = pred * E[:, reading].")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with pred * E[:, reading].")''',
'''def filter_step(belief, A, E, reading):
    pred = belief @ A
    u = pred * E[:, reading]
    return u / u.sum()'''),
]
