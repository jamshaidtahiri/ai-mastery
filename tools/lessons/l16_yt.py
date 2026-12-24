YT = [
(1, "count the clashes in a plan",
 "Complete `count_clashes`: the number of pairs in `E` that got the same value. Zero means the plan is valid; min-conflicts (section 5) works by driving this number down.",
'''def count_clashes(plan):
    return sum(... for a, b in E)    # 1 for each pair with equal values

print(count_clashes(valid[0]), count_clashes({v: 1 for v in V}))''',
'''try:
    a = count_clashes(valid[0]); b = count_clashes({v: 1 for v in V})
    if a == 0 and b == len(E) == 12 and all(count_clashes(p) == 0 for p in valid):
        print(f"Right: every valid plan scores 0; giving all seven the same slot breaks all {b} constraints. A repair search moves one variable at a time to lower this count.")
    else:
        print(f"Not yet: got {a} and {b}, expected 0 and 12. Use plan[a] == plan[b] inside the sum.")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with plan[a] == plan[b].")''',
'''def count_clashes(plan):
    return sum(plan[a] == plan[b] for a, b in E)'''),
(9, "the most constrained variable first",
 "Backtracking does better when it fills the variable with the fewest values left (the MRV rule). Complete `pick_variable`.",
'''def pick_variable(domains, assigned):
    """domains: {variable: set of values still allowed}; assigned: set of filled variables."""
    open_vars = [v for v in domains if v not in assigned]
    return min(open_vars, key=...)   # fewest values left

print(pick_variable({"A": {1, 2, 3}, "B": {2}, "C": {1, 3}}, set()))''',
'''try:
    a = pick_variable({"A": {1, 2, 3}, "B": {2}, "C": {1, 3}}, set()); b = pick_variable({"A": {1, 2, 3}, "B": {2}, "C": {1, 3}}, {"B"})
    if a == "B" and b == "C":
        print("Right: B first, as only one value fits; with B filled, C (two values) comes before A (three). A variable with no values left shows a dead end at once.")
    else:
        print(f"Not yet: got {a} and {b}, expected B and C. key=lambda v: len(domains[v]).")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with lambda v: len(domains[v]).")''',
'''def pick_variable(domains, assigned):
    open_vars = [v for v in domains if v not in assigned]
    return min(open_vars, key=lambda v: len(domains[v]))'''),
]
