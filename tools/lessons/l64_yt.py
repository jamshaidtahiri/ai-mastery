YT = [
(5, "check a plan before running it",
 "Write `first_bad(plan)`: given a written plan, a list of `(kind, name, args)` as `plan_steps` returns, give the position of the first step the program would refuse (kind \"bad\"), or `None` if every step may run. This is the check `plan_exec` makes when `validate=True`.",
'''def first_bad(plan):
    return ...

g = random.Random(5); w = plan_steps(TASK["sum2-0"]["plan"], g, 0.5); print([k for k, _, _ in w], first_bad(w))''',
'''try:
    g = random.Random(9); ok = True
    for _ in range(300):
        t = T[g.randrange(len(T))]; w = plan_steps(t["plan"], g, 0.4)
        want = next((i for i, s in enumerate(w) if s[0] == "bad"), None)
        ok = ok and first_bad(w) == want
    if ok and first_bad([]) is None:
        print("Right: one pass over the plan before any tool runs. A plan that fails it goes back to the planner, so nothing is left half done.")
    else:
        print("Not yet. Return the first i where plan[i][0] == 'bad', or None: next((i for i, s in enumerate(plan) if s[0] == 'bad'), None).")
except (TypeError, IndexError, KeyError):
    print("Not yet: return a number or None.")''',
'''def first_bad(plan):
    return next((i for i, s in enumerate(plan) if s[0] == "bad"), None)'''),
(9, "a goal the planner cannot reach",
 "Write `reachable(goal)`: True if `bfs` finds a plan from flying and armed to a state with every fact in `goal`, False if it cannot. Then try a goal no action can make true, such as `{\"landed\", \"flying\"}`.",
'''def reachable(goal):
    return ...

print(reachable({"flying", "fresh"}), reachable({"landed", "flying"}))''',
'''try:
    if reachable({"flying", "fresh"}) is True and reachable({"landed", "flying"}) is False and reachable({"off", "fresh"}) is True:
        print("Right: breadth-first search tries every reachable state, so when it returns None no plan exists under these rules. A language model asked the same thing may still write a plan; the checker says it cannot work.")
    else:
        print("Not yet. Return bfs(goal) is not None.")
except (TypeError, AttributeError):
    print("Not yet: return True or False.")''',
'''def reachable(goal):
    return bfs(goal) is not None'''),
]
