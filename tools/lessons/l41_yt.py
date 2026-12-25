YT = [
(1, "one REINFORCE step by hand",
 "Complete `reinforce_step` for a softmax policy: each score moves by lr × G × (1 if it is the chosen action else 0, minus its chance).",
'''def reinforce_step(pref, a, G, lr):
    p = softmax(pref)
    onehot = np.eye(len(pref))[a]
    return ...                       # pref plus lr times G times (onehot minus p)

print(softmax(reinforce_step(np.zeros(2), 0, 1.0, 0.4)).round(2))''',
'''try:
    a = softmax(reinforce_step(np.zeros(2), 0, 1.0, 0.4)); b = softmax(reinforce_step(np.zeros(2), 0, -1.0, 0.4))
    if np.allclose(a, [0.6, 0.4], atol=0.005) and np.allclose(b, [0.4, 0.6], atol=0.005):
        print("Right: 0.60 and 0.40 after a good trip on route A, as on the page; a bad trip pushes the other way.")
    else:
        print(f"Not yet: got {a}. Return pref + lr * G * (onehot - p).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with pref + lr * G * (onehot - p).")''',
'''def reinforce_step(pref, a, G, lr):
    p = softmax(pref)
    onehot = np.eye(len(pref))[a]
    return pref + lr * G * (onehot - p)'''),
(1, "PPO's clipped objective",
 "Complete `ppo_term` for one action: the smaller of ratio × A and clip(ratio, 1 − eps, 1 + eps) × A.",
'''def ppo_term(ratio, A, eps=0.2):
    return ...                       # min of ratio * A and np.clip(ratio, 1 - eps, 1 + eps) * A

print(ppo_term(1.5, 2.0), ppo_term(1.5, -2.0), ppo_term(0.5, 2.0), ppo_term(0.5, -2.0))''',
'''try:
    a, b, c, d = ppo_term(1.5, 2.0), ppo_term(1.5, -2.0), ppo_term(0.5, 2.0), ppo_term(0.5, -2.0)
    if abs(a - 2.4) < 1e-9 and abs(b + 3.0) < 1e-9 and abs(c - 1.0) < 1e-9 and abs(d + 1.6) < 1e-9:
        print("Right: 2.4 (no reward past +20%) and -1.6 (no reward for cutting a bad action past -20%): both clipped. -3.0 and 1.0 are moves the wrong way (a bad action's chance rose, a good one's fell), so they are not clipped and get pulled back.")
    else:
        print(f"Not yet: got {a}, {b}, {c}. Return min(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with min(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A).")''',
'''def ppo_term(ratio, A, eps=0.2):
    return min(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A)'''),
(3, "how often do runs learn?",
 "Train PPO with seeds 1 and 2 and count how many of the three runs (with seed 0 from above) land softly more than 90% of the time.",
'''def count_learners(alg, seeds):
    count = 0
    for s in seeds:
        pol, _ = train(alg, seed=s)
        soft, steps = evaluate(pol, 300)
        count += ...                 # 1 if soft is above 0.9, else 0
    return count

print("PPO runs that learned (seeds 1 and 2):", count_learners("ppo", [1, 2]))''',
'''try:
    if count_learners.__code__.co_argcount == 2:
        n = count_learners("ppo", [1])
        if n == 1:
            print("Right: the PPO run with seed 1 learned too. Counting how many runs succeed, not just the best one, is the honest way to compare methods.")
        else:
            print(f"Not yet: got {n} for seed 1. count += int(soft > 0.9).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with int(soft > 0.9).")''',
'''def count_learners(alg, seeds):
    count = 0
    for s in seeds:
        pol, _ = train(alg, seed=s)
        soft, steps = evaluate(pol, 300)
        count += int(soft > 0.9)
    return count'''),
]
