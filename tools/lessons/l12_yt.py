YT = [
(3, "a chance from the stories",
 "Every question can be answered by adding up stories. Complete `p_alarm`: the chance that the motor alarm sounds, with no evidence at all.",
'''def p_alarm():
    total = 0.0
    for b, i, f, m in stories:
        if m == 1:
            total += ...             # the chance of this story
    return total

print(p_alarm())''',
'''try:
    a = float(p_alarm())
    if abs(a - ask("M", {})) < 1e-12 and abs(a - (0.1 * 0.9 + 0.9 * 0.05)) < 1e-12:
        print(f"Right: {a:.3f}. Only the bearing drives the alarm, so it is 0.1 x 0.9 + 0.9 x 0.05; adding the 8 stories with M = 1 gives the same.")
    else:
        print(f"Not yet: got {a}, expected {ask('M', {}):.4f}. Add joint(b, i, f, m).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with joint(b, i, f, m).")''',
'''def p_alarm():
    total = 0.0
    for b, i, f, m in stories:
        if m == 1:
            total += joint(b, i, f, m)
    return total'''),
(7, "an answer from the simulated flights",
 "With 100,000 simulated flights you can answer by counting instead of adding stories. Estimate P(bearing worn | feed dropped) from the arrays `B` and `F`.",
'''def estimate_b_given_f(B, F):
    B, F = np.asarray(B), np.asarray(F)
    return ...                       # among flights with F == 1, the share with B == 1

print(estimate_b_given_f(B, F))''',
'''try:
    e = float(estimate_b_given_f(B, F)); exact = ask("B", {"F": 1})
    if abs(e - exact) < 0.01:
        print(f"Right: counting gives {e:.4f}, exact inference {exact:.4f}. Sampling works for networks far too big to add up every story, at the price of a little noise.")
    else:
        print(f"Not yet: got {e}, expected about {exact:.4f}. Return B[F == 1].mean().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with B[F == 1].mean().")''',
'''def estimate_b_given_f(B, F):
    B, F = np.asarray(B), np.asarray(F)
    return B[F == 1].mean()'''),
]
