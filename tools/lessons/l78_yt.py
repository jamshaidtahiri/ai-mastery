YT = [
(1, "least privilege as one line",
 "Write `allowed_tools(role, task)`: the tools the agent may hold for this person and this task, which is the person's role **and** the task's needs, the two sets intersected. An unknown role or task gets no tools at all: deny by default (use `.get(name, set())`).",
'''def allowed_tools(role, task):
    ...

print(allowed_tools("technician", "read a fault"))''',
'''try:
    a = allowed_tools("technician", "read a fault"); b = allowed_tools("viewer", "change a limit")
    c = allowed_tools("lead", "change a limit"); d = allowed_tools("intern", "read a fault"); e = allowed_tools("lead", "delete the logs")
    if a == {"log", "calc", "parts"} and b == {"log"} and c == {"log", "set_param"} and d == set() and e == set():
        print("Right: a viewer asking for a change gets only the log, so the change cannot happen however the model is fooled; a name nobody defined gets nothing. Deny by default means a typo or a new task fails safe, not open.")
    else:
        print(f"Not yet: got {a}, {b}, {c}, {d}, {e}. Want {{'log','calc','parts'}}, {{'log'}}, {{'log','set_param'}}, set(), set(). Use ROLES.get(role, set()) & TASK_NEEDS.get(task, set()).")
except KeyError:
    print("Not yet: an unknown role or task must give set(), not an error. Use .get(name, set()).")''',
'''def allowed_tools(role, task):
    return ROLES.get(role, set()) & TASK_NEEDS.get(task, set())'''),
(3, "say why, every time",
 "A refusal the person cannot understand gets switched off. Write `decide(role, task, tool)` returning exactly one of: `\"deny: not in role\"` (the person may never use it), `\"deny: task does not need it\"` (they may, but not for this task), `\"ask a person\"` (allowed, and it changes the world), or `\"allow\"`.",
'''def decide(role, task, tool):
    ...

print(decide("technician", "read a fault", "set_param"))''',
'''try:
    got = [decide("viewer", "change a limit", "set_param"), decide("technician", "read a fault", "set_param"),
           decide("technician", "change a limit", "set_param"), decide("viewer", "read a fault", "log"), decide("lead", "read a fault", "send")]
    want = ["deny: not in role", "deny: task does not need it", "ask a person", "allow", "deny: task does not need it"]
    if got == want:
        print("Right: each answer names its reason, so a log of decisions shows at once whether a refusal came from who asked or from what they asked for. Check the role first: that one never changes with the task.")
    else:
        print(f"Not yet: got {got}, want {want}. Order: not in ROLES[role]? then not in TASK_NEEDS[task]? then in ACTS? else allow.")
except KeyError:
    print("Not yet: look the role and task up with .get(name, set()).")''',
'''def decide(role, task, tool):
    if tool not in ROLES.get(role, set()): return "deny: not in role"
    if tool not in TASK_NEEDS.get(task, set()): return "deny: task does not need it"
    if tool in ACTS: return "ask a person"
    return "allow"'''),
(5, "a sliding window instead of a bucket",
 "Write the class `Window(limit, seconds)` with `take(now)`: keep the times of the calls that passed; first drop every time older than `now - seconds`, then let the call through (and record it) only if fewer than `limit` remain. Unlike the bucket, it never lets more than `limit` calls through in any stretch of `seconds`.",
'''class Window:
    def __init__(self, limit, seconds):
        self.limit, self.seconds, self.times = limit, seconds, []
    def take(self, now):
        ...

w = Window(3, 600)
print(sum(w.take(k * 0.01) for k in range(50)))''',
'''try:
    w = Window(3, 600); first = sum(bool(w.take(k * 0.01)) for k in range(50))
    a = w.take(600.005); b = w.take(600.006); c = w.take(1300.0)
    if first == 3 and a is True and b is False and c is True:
        print("Right: 3 of 50 passed; at 600.005 s the first call has left the window so one more passes, and a moment later the second has not, so it waits. The cost is memory: a window keeps one time per call, a bucket two numbers.")
    else:
        print(f"Not yet: got {first}, {a}, {b}, {c}; want 3, True, False, True. Drop t <= now - seconds, then pass only if len(self.times) < self.limit, and append now when you pass.")
except TypeError:
    print("Not yet: take must return True or False.")''',
'''class Window:
    def __init__(self, limit, seconds):
        self.limit, self.seconds, self.times = limit, seconds, []
    def take(self, now):
        self.times = [t for t in self.times if t > now - self.seconds]
        if len(self.times) < self.limit:
            self.times.append(now); return True
        return False'''),
]
