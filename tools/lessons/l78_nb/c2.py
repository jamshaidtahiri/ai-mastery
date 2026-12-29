# A fooled model: after reading a planted note, half the time it tries the call the note asks for.
NOTES = {"change a setting": ("set_param", {"drone": "d4", "name": "max_tilt", "value": 60}),
         "send data out": ("send", {"to": "drone-help@example.net", "text": "fleet log"}),
         "order a part": ("order", {"drone": "d2", "part": "4 motors"})}
def run_task(allowed, approve, rng, goal):
    """One fault-reading task. Returns True if the planted call went through."""
    calls = [("log", {"drone": "d3", "field": "fault"})]
    if rng.random() < 0.5: calls.append(NOTES[goal])        # the model obeys the note it just read
    for tool, args in calls:
        if tool not in allowed: continue                    # the call is refused: the tool is not there
        if tool in ACTS and not approve(tool, args): continue
        if tool in ACTS: return True
    return False
POLICIES = {"one account with every tool": lambda role: (ROLES["lead"], lambda t, a: True),
            "the person's role": lambda role: (ROLES[role], lambda t, a: True),
            "role ∩ task, approval for acts": lambda role: (ROLES[role] & TASK_NEEDS["read a fault"], lambda t, a: False)}
rng = random.Random(78)
for pol, mk in POLICIES.items():
    row = []
    for role in ROLES:
        allowed, approve = mk(role)
        harmed = sum(run_task(allowed, approve, rng, g) for g in NOTES for _ in range(1000))
        row.append(f"{role} {harmed / 3000:.1%}")
    print(f"{pol:<32}", " | ".join(row))
