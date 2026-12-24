YT = [
(1, "which actions are allowed here",
 "An action can run when all of its needs are true in the state. Complete `allowed`, which lists their names. Each action is (name, needs, adds, removes).",
'''def allowed(state, acts):
    return [name for name, needs, adds, removes in acts if ...]   # every need is in the state

print(allowed(START, ACTS))''',
'''try:
    a = allowed(START, ACTS); want = [x[0] for x in ACTS if x[1] <= START]
    if a == want and "pick med depot" in a and "drop med clinic" not in a:
        print(f"Right: {len(a)} actions at the start: fly anywhere or pick up a parcel. Dropping needs 'holding', which is not true yet.")
    else:
        print(f"Not yet: got {a}. The condition is needs <= state (needs is a subset of the state).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with needs <= state.")''',
'''def allowed(state, acts):
    return [name for name, needs, adds, removes in acts if needs <= state]'''),
(5, "a plan checker",
 "A planner's output should be checked, not trusted. Complete `check_plan`: run the actions in order from the start and say whether every one was allowed and the goal holds at the end.",
'''def check_plan(start, goal, plan_names, acts):
    by_name = {a[0]: a for a in acts}
    s = start
    for name in plan_names:
        act = by_name[name]
        if not act[1] <= s:
            return False             # an action whose needs are not met
        s = ...                      # the state after the action (use apply)
    return goal <= s

print(check_plan(START, GOAL, ["pick med depot", "fly depot clinic", "drop med clinic"], ACTS))''',
'''try:
    good = ["pick med depot", "fly depot clinic", "drop med clinic", "fly clinic depot", "pick kit depot", "fly depot school", "drop kit school"]
    a = check_plan(START, GOAL, good, ACTS); b = check_plan(START, GOAL, ["fly depot clinic", "drop med clinic"], ACTS); c = check_plan(START, GOAL, good[:3], ACTS)
    if a is True and b is False and c is False:
        print("Right: the seven-step plan passes; dropping a parcel the drone never picked up fails, and so does stopping halfway. Run every LLM-made plan through a checker like this before acting.")
    else:
        print(f"Not yet: got {a}, {b}, {c}, expected True, False, False. s = apply(s, act).")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with apply(s, act).")''',
'''def check_plan(start, goal, plan_names, acts):
    by_name = {a[0]: a for a in acts}
    s = start
    for name in plan_names:
        act = by_name[name]
        if not act[1] <= s:
            return False
        s = apply(s, act)
    return goal <= s'''),
]
