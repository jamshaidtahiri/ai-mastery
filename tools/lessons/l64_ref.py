"""Lesson 64 experiment: ReAct (decide one step at a time) against plan-and-execute (one call writes the whole plan, a program runs it,
one call answers), on the workshop tasks plus six that need a result before the next step can be chosen."""
import sys, json, random, statistics as st; sys.path.insert(0, "/home/user/s9"); sys.path.insert(0, "/home/user/s10")
import world
from world import *
R = {}
T = [t for t in make_tasks() if t["kind"] != "search"]
DS = sorted(FLEET)
for f in ("hours", "cycles", "motor_temp"):                         # the next step depends on what the first six return
    for most in (True, False):
        pick = (max if most else min)(DS, key=lambda d: FLEET[d][f])
        T.append(dict(id=f"find-{'most' if most else 'least'}-{f}", kind="find", text=f"Which model is the drone with the {'most' if most else 'fewest'} {f.replace('_', ' ')}?",
                      plan=[("log", {"drone": d, "field": f}) for d in DS] + [("log", lambda obs, most=most: {"drone": DS[(max if most else min)(range(6), key=lambda i: obs[i])], "field": "model"})],
                      answer=lambda obs: obs[6], truth=FLEET[pick]["model"]))
R["tasks"] = dict(__import__("collections").Counter(t["kind"] for t in T))
def W(x): return len(str(x).split())
# ---------- ReAct: the Lesson 60 loop, one model call a step
def react(task, m):
    r = run(task, m, max_steps=16); return dict(ok=r["ok"], calls=r["steps"], tools=sum(k in TOOLS for k, _ in r["trace"]), read=r["read"])
# ---------- plan-and-execute: a planner call writes steps, the program runs them, an answer call answers
def plan_steps(steps, rng, p):
    """The stand-in planner: writes each remaining step, slipping with probability p in Lesson 60's five ways (SLIPS). A reply that is not
    JSON, an unknown tool or broken arguments make a step the program can refuse; a repeat writes the step twice (one wasted call); an early
    stop leaves the step out, which nothing reports."""
    out = []
    for name, args in steps:
        if rng.random() < p:
            kind = rng.choices(list(SLIPS), weights=list(SLIPS.values()))[0]
            if kind in ("bad_json", "unknown_tool", "bad_args"): out.append(("bad", name, args))
            elif kind == "repeat": out += [("ok", name, args), ("dup", name, args)]
            continue
        out.append(("ok", name, args))
    return out
def plan_exec(task, rng, p=0.10, validate=True, replan_on="error", base=180):
    """replan_on: 'error' (replan from the failed step). For 'find' tasks the planner cannot know the last step until the six logs are back,
    so it plans the six, and a second planner call adds the last. validate: check every step before running any."""
    obs = []; calls = 0; read = 0; tools = 0; wasted = 0; plan_words = 0; k = 0; plan = task["plan"]
    stages = [plan[:6], plan[6:]] if task["kind"] == "find" else [plan]
    for stage in stages:
        todo = list(stage)
        for attempt in range(4):                                              # up to three replans a stage
            calls += 1; read += base + W(task["text"]) + plan_words + W(json.dumps(obs, default=str))
            written = plan_steps(todo, rng, p); plan_words += 6 * len(written)
            if validate and any(s[0] == "bad" for s in written):
                continue                                                      # refused before anything runs: replan
            done = 0; failed = False
            for kind, name, args in written:
                try: a = args(obs) if callable(args) else args
                except IndexError: kind = "bad"                               # it needs a result from a step that was left out
                if kind == "bad": wasted += done; failed = True; break        # found only when it runs
                if kind == "dup": TOOLS[name](**a); tools += 1; continue      # the same call twice: its second result is not used
                try: obs.append(TOOLS[name](**a)); tools += 1; done += 1
                except (ToolError, SyntaxError, TypeError): tools += 1; wasted += done; failed = True; break   # the tool refused it
            todo = todo[done:] if failed else []
            if not failed: break
        if todo: return dict(ok=False, calls=calls, tools=tools, read=read, wasted=wasted)
    for attempt in range(3):                                                  # the answer call: a guess is fatal, other slips are retried
        calls += 1; read += base + W(task["text"]) + plan_words + W(json.dumps(obs, default=str))
        if rng.random() >= p: break
        if rng.random() < SLIPS["early_stop"] / sum(SLIPS.values()): return dict(ok=False, calls=calls, tools=tools, read=read, wasted=wasted)
    else: return dict(ok=False, calls=calls, tools=tools, read=read, wasted=wasted)
    try: got = task["answer"](obs)
    except (IndexError, TypeError, ToolError, SyntaxError, KeyError): got = None
    return dict(ok=correct(task, got), calls=calls, tools=tools, read=read, wasted=wasted)
REPS = 200
def summarise(rs): return dict(ok=round(st.mean(r["ok"] for r in rs), 3), calls=round(st.mean(r["calls"] for r in rs), 2),
                               tools=round(st.mean(r["tools"] for r in rs), 2), read=round(st.mean(r["read"] for r in rs)))
R["by_kind"] = {}
for kind in ("lookup", "compute", "compare", "aggregate", "find"):
    ts = [t for t in T if t["kind"] == kind]
    m = StandIn(p_slip=0.10, seed=64); a = [react(t, m) for t in ts for _ in range(REPS)]
    rng = random.Random(64); b = [plan_exec(t, rng) for t in ts for _ in range(REPS)]
    R["by_kind"][kind] = {"ReAct": summarise(a), "plan-and-execute": summarise(b)}
allr = {}
for name, f in (("ReAct", lambda: (lambda m: [react(t, m) for t in T for _ in range(REPS)])(StandIn(p_slip=0.10, seed=65))),
                ("plan-and-execute", lambda: (lambda g: [plan_exec(t, g) for t in T for _ in range(REPS)])(random.Random(65))),
                ("plan-and-execute, no check before running", lambda: (lambda g: [plan_exec(t, g, validate=False) for t in T for _ in range(REPS)])(random.Random(65)))):
    rs = f(); allr[name] = summarise(rs) | ({"wasted": round(st.mean(r.get("wasted", 0) for r in rs), 3)} if "plan" in name else {})
R["all"] = allr
# no slips at all: the cost difference alone
m = StandIn(p_slip=0.0, seed=1); rng = random.Random(1)
R["clean"] = {"ReAct": summarise([react(t, m) for t in T]), "plan-and-execute": summarise([plan_exec(t, rng, p=0.0) for t in T])}
# ---------- a classical plan check: steps with preconditions, as in Lesson 17
ACTIONS = {"land": (set(), {"landed"}, {"flying"}), "power_off": ({"landed"}, {"off"}, {"armed"}), "swap_battery": ({"off"}, {"fresh"}, set()),
           "power_on": ({"fresh"}, {"armed"}, {"off"}), "take_off": ({"armed", "fresh"}, {"flying"}, {"landed"})}
def valid(plan, state=frozenset({"flying", "armed"})):
    s = set(state)
    for i, a in enumerate(plan):
        pre, add, dele = ACTIONS[a]
        if not pre <= s: return i, sorted(pre - s)
        s = (s - dele) | add
    return None, []
def bfs(goal, state=frozenset({"flying", "armed"})):
    from collections import deque
    q = deque([(frozenset(state), [])]); seen = {frozenset(state)}
    while q:
        s, p = q.popleft()
        if goal <= s and len(p) > 0: return p
        for a, (pre, add, dele) in ACTIONS.items():
            if pre <= s:
                n = frozenset((s - dele) | add)
                if n not in seen: seen.add(n); q.append((n, p + [a]))
GOAL = {"flying", "fresh"}
R["classical"] = dict(found=bfs(GOAL), bad=["land", "swap_battery", "power_off", "power_on", "take_off"], bad_check=valid(["land", "swap_battery", "power_off", "power_on", "take_off"]),
                      good_check=valid(bfs(GOAL)))
json.dump(R, open("/home/user/s10/l64/r.json", "w"), indent=1, default=str)
# ---------- the assumption that matters: is a step written blind, as part of a whole plan, as likely to be right as one written after seeing results?
R["planner_slip"] = {}
for p in (0.10, 0.15, 0.20, 0.25, 0.30):
    g = random.Random(66); R["planner_slip"][str(p)] = summarise([plan_exec(t, g, p=p) for t in T for _ in range(REPS)])["ok"]
json.dump(R, open("/home/user/s10/l64/r.json", "w"), indent=1, default=str)
