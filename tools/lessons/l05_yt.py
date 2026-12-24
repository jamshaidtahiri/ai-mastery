YT = [
(5, "Bayes' rule as a function",
 "Complete `p_faulty_given_alarm` from the three numbers of the factory: how common faults are, how often the test catches one, and how often it raises a false alarm.",
'''def p_faulty_given_alarm(rate, catch, false_alarm):
    true_alarm_share = rate * catch
    false_alarm_share = ...          # good boards that still raise the alarm
    return ...

print(p_faulty_given_alarm(0.02, 0.95, 0.05))''',
'''try:
    a = float(p_faulty_given_alarm(0.02, 0.95, 0.05)); b = float(p_faulty_given_alarm(0.2, 0.95, 0.05)); c = float(p_faulty_given_alarm(0.02, 0.95, 0.0))
    if abs(a - 0.2794) < 1e-3 and abs(b - 0.826) < 1e-3 and abs(c - 1) < 1e-9:
        print(f"Right: only {a:.1%} of alarms are real faults when faults are rare, but {b:.1%} when one board in five is faulty. A test is only as good as the base rate allows.")
    else:
        print(f"Not yet: got {a}, expected about 0.279. The false-alarm share is (1 - rate) * false_alarm; return true / (true + false).")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first. false_alarm_share = (1 - rate) * false_alarm; return true_alarm_share / (true_alarm_share + false_alarm_share).")''',
'''def p_faulty_given_alarm(rate, catch, false_alarm):
    true_alarm_share = rate * catch
    false_alarm_share = (1 - rate) * false_alarm
    return true_alarm_share / (true_alarm_share + false_alarm_share)'''),
(10, "expected value and variance of any list of outcomes",
 "Complete `mean_var` for outcomes with their chances, then check it on the die and on a loaded die.",
'''def mean_var(values, probs):
    values, probs = np.asarray(values, float), np.asarray(probs, float)
    m = ...                          # sum of value x chance
    v = ...                          # sum of (value - m)**2 x chance
    return m, v

print(mean_var(die, [1/6] * 6))''',
'''try:
    m1, v1 = mean_var(die, [1 / 6] * 6); m2, v2 = mean_var([1, 2, 3, 4, 5, 6], [0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    if abs(m1 - 3.5) < 1e-9 and abs(v1 - 35 / 12) < 1e-9 and abs(m2 - 2.5) < 1e-9 and abs(v2 - 3.25) < 1e-9:
        print(f"Right: a fair die has mean 3.5 and variance {v1:.3f}; a die that lands on 1 half the time has mean {m2:g} and variance {v2:g}. The weights are the chances.")
    else:
        print(f"Not yet: fair die gave ({m1}, {v1}), expected (3.5, 2.917). m = (values * probs).sum(); v = ((values - m) ** 2 * probs).sum().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. m = (values * probs).sum() and v = ((values - m) ** 2 * probs).sum().")''',
'''def mean_var(values, probs):
    values, probs = np.asarray(values, float), np.asarray(probs, float)
    m = (values * probs).sum()
    v = ((values - m) ** 2 * probs).sum()
    return m, v'''),
]
