YT = [
(3, "the group advantages",
 "Complete `group_advantages` for one group of rewards: each reward minus the group average, divided by the group's standard deviation (use `np.std`, the population form). Return zeros when the spread is zero.",
'''def group_advantages(rewards):
    r = np.asarray(rewards, dtype=float)
    sd = r.std()
    if sd == 0:
        return np.zeros_like(r)
    return ...                       # (r minus its mean) divided by sd

print(group_advantages([1, 0, 0, 1, 0, 0, 0, 0]).round(2))''',
'''try:
    a = group_advantages([1, 0, 0, 1, 0, 0, 0, 0]); b = group_advantages([1, 1, 1, 1])
    if np.allclose(a[[0, 1]], [1.732, -0.577], atol=1e-3) and np.allclose(b, 0) and abs(a.sum()) < 1e-9:
        print("Right: +1.73 for the right answers and -0.58 for the wrong ones, adding up to zero; a group that is all right teaches nothing.")
    else:
        print(f"Not yet: got {a}. Return (r - r.mean()) / sd.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with (r - r.mean()) / sd.")''',
'''def group_advantages(rewards):
    r = np.asarray(rewards, dtype=float)
    sd = r.std()
    if sd == 0:
        return np.zeros_like(r)
    return (r - r.mean()) / sd'''),
(3, "how many groups teach something",
 "Complete `mixed_share`: the chance that a group of G tries holds both a right and a wrong answer, when each try is right with chance p. It is 1 minus the chance all are right minus the chance all are wrong.",
'''def mixed_share(p, G):
    return ...                       # 1 - p ** G - (1 - p) ** G

print(round(mixed_share(0.25, 8), 3), round(mixed_share(0.05, 8), 3), round(mixed_share(0.05, 16), 3))''',
'''try:
    a, b, c = mixed_share(0.25, 8), mixed_share(0.05, 8), mixed_share(0.05, 16)
    if abs(a - 0.8999) < 1e-3 and abs(b - 0.3366) < 1e-3 and abs(c - 0.5599) < 1e-3:
        print("Right: 90% of groups teach something at p = 0.25, but only 34% at p = 0.05; doubling the group to 16 lifts that to 56%.")
    else:
        print(f"Not yet: got {a}. Return 1 - p ** G - (1 - p) ** G.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with 1 - p ** G - (1 - p) ** G.")''',
'''def mixed_share(p, G):
    return 1 - p ** G - (1 - p) ** G'''),
(5, "the reverse KL at one token",
 "Complete `reverse_kl` for one position: the sum over tokens of p_student × ln(p_student ÷ p_teacher).",
'''def reverse_kl(p_student, p_teacher):
    ps, pt = np.asarray(p_student, dtype=float), np.asarray(p_teacher, dtype=float)
    return ...                       # sum of ps * ln(ps / pt)

print(round(reverse_kl([0.6, 0.4], [0.1, 0.9]), 3))''',
'''try:
    a, b = reverse_kl([0.6, 0.4], [0.1, 0.9]), reverse_kl([0.3, 0.7], [0.3, 0.7])
    if abs(a - 0.7508) < 1e-3 and abs(b) < 1e-9:
        print("Right: 0.751 nats, as on the page, and zero when the student already agrees with the teacher.")
    else:
        print(f"Not yet: got {a}. Return float((ps * np.log(ps / pt)).sum()).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with float((ps * np.log(ps / pt)).sum()).")''',
'''def reverse_kl(p_student, p_teacher):
    ps, pt = np.asarray(p_student, dtype=float), np.asarray(p_teacher, dtype=float)
    return float((ps * np.log(ps / pt)).sum())'''),
]
