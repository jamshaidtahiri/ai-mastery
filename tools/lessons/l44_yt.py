YT = [
(1, "is it an equilibrium?",
 "Complete `is_nash` for a team game with a shared payoff table: the pair (a1, a2) is an equilibrium if neither drone can raise the payoff by changing only its own action.",
'''def is_nash(payoff, a1, a2):
    v = payoff[a1, a2]
    best1 = payoff[:, a2].max()      # the best drone 1 can do if drone 2 keeps a2
    best2 = ...                      # the best drone 2 can do if drone 1 keeps a1
    return bool(v >= best1 and v >= best2)

print(is_nash(CORRIDOR, 0, 0), is_nash(CORRIDOR, 0, 1))''',
'''try:
    tests = [is_nash(CORRIDOR, 0, 0), is_nash(CORRIDOR, 0, 1), is_nash(TRAP, 2, 2), is_nash(TRAP, 0, 0), is_nash(TRAP, 0, 2)]
    if tests == [True, False, True, True, False]:
        print("Right: both conventions are equilibria, a bump is not; in the trap game (C, C) and (A, A) both are, which is why learners can settle on the poorer one.")
    else:
        print(f"Not yet: got {tests}. best2 = payoff[a1, :].max().")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with payoff[a1, :].max().")''',
'''def is_nash(payoff, a1, a2):
    v = payoff[a1, a2]
    best1 = payoff[:, a2].max()
    best2 = payoff[a1, :].max()
    return bool(v >= best1 and v >= best2)'''),
(3, "the value against a random partner",
 "Complete `vs_random`: what each of drone 1's actions is worth on average when drone 2 still picks at random, the mean of each row of the table.",
'''def vs_random(payoff):
    return ...                       # the mean of each row

print(vs_random(TRAP).round(2))''',
'''try:
    v = np.asarray(vs_random(TRAP), dtype=float)
    if v.shape == (3,) and np.allclose(v, [-10 / 3, -10 / 3, 3]):
        print("Right: A and B are worth -3.33 against a random partner, C +3. That is the trap: early on, C looks best to an independent learner.")
    else:
        print(f"Not yet: got {v}. Return payoff.mean(axis=1).")
except (TypeError, ValueError, AttributeError):
    print("Not yet: run the cell above first, and replace the ... with payoff.mean(axis=1).")''',
'''def vs_random(payoff):
    return payoff.mean(axis=1)'''),
(7, "how the joint table grows",
 "Complete `joint_actions`: the number of joint actions for n drones with k moves each.",
'''def joint_actions(n, k=5):
    return ...                       # k to the power n

print([joint_actions(n) for n in (1, 2, 4, 10)])''',
'''try:
    v = [joint_actions(n) for n in (1, 2, 4, 10)]
    if v == [5, 25, 625, 9765625]:
        print("Right: 5, 25, 625 and nearly 10 million. A joint table stops being possible long before a swarm is large.")
    else:
        print(f"Not yet: got {v}. Return k ** n.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with k ** n.")''',
'''def joint_actions(n, k=5):
    return k ** n'''),
]
