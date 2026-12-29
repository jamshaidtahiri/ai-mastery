"""Lesson 68 experiment: one agent against a team, for a job that splits into independent parts and a job whose steps depend on each other."""
import sys, json, statistics as stt
sys.path.insert(0, "/home/user/s11")
from s11kit import *
R = {}
def ask(d, field):
    return dict(id=f"{field}-{d}", kind="lookup", text=f"What is the {field.replace('_', ' ')} of drone {d}?", plan=[("log", {"drone": d, "field": field})],
                answer=lambda obs: obs[0], truth=FLEET[d][field])
def left(d):
    return dict(id=f"left-{d}", kind="compute", text=f"How many battery cycles does drone {d} have left before the limit of {MAX_CYCLES}?",
                plan=[("log", {"drone": d, "field": "cycles"}), ("calc", lambda obs: {"expression": f"{MAX_CYCLES} - {obs[0]}"})],
                answer=lambda obs: obs[1], truth=MAX_CYCLES - FLEET[d]["cycles"])
DR = sorted(FLEET)
FLEET_JOB = [t for d in DR for t in (left(d), ask(d, "motor_temp"), ask(d, "fault"))]      # 18 parts, 24 calls, no part needs another
# the step-by-step job: which drone has flown most, what model is it, how many parts does that model have
top = max(DR, key=lambda d: FLEET[d]["hours"]); mdl = FLEET[top]["model"]
CHAIN_ONE = dict(id="chain", kind="chain", text="Find the drone that has flown the most hours, read its model, and say how many parts that model has.",
    plan=[("log", {"drone": d, "field": "hours"}) for d in DR] + [("log", lambda obs: {"drone": DR[max(range(6), key=lambda i: obs[i])], "field": "model"}),
          ("parts", lambda obs: {"model": obs[6]})], answer=lambda obs: len(obs[7]), truth=len(PARTS[mdl]))
def stage1():
    return dict(id="s1", kind="chain", text="Which drone, d1 to d6, has flown the most hours?", plan=[("log", {"drone": d, "field": "hours"}) for d in DR],
                answer=lambda obs: DR[max(range(6), key=lambda i: obs[i])], truth=top)
def stage2(x):
    return dict(id="s2", kind="chain", text=f"What model is drone {x}?", plan=[("log", {"drone": str(x), "field": "model"})], answer=lambda obs: obs[0], truth=mdl)
def stage3(x):
    return dict(id="s3", kind="chain", text=f"How many parts does the model {x} have?", plan=[("parts", {"model": str(x)})], answer=lambda obs: len(obs[0]), truth=len(PARTS[mdl]))
def chain_team(make_model, pw=180):
    read = steps = 0; x = None; rs = []
    for k, mk in enumerate((lambda _: stage1(), stage2, stage3)):
        t = mk(x); r = run(t, make_model(k), max_steps=4 * len(t["plan"]) + 4, prompt_words=pw); rs.append(r)
        read += r["read"]; steps += r["steps"]; x = r["answer"]
    read += pw + words(CHAIN_ONE["text"]) + sum(words(json.dumps(r["answer"], default=str)) for r in rs)
    return dict(ok=correct(stage3(mdl), x), read=read, steps=steps, time=steps, runs=rs)
def single(jb, mm):
    r = run(jb, mm, max_steps=4 * len(jb["plan"]) + 4)
    ok = job_ok(jb, r["answer"]) if jb["kind"] == "job" else r["ok"]
    return dict(ok=ok, read=r["read"], steps=r["steps"], time=r["steps"], context=r["context"])
N = 2000
def summ(rs, budget=None):
    out = dict(ok=round(stt.mean(r["ok"] for r in rs), 4), read=round(stt.mean(r["read"] for r in rs)), steps=round(stt.mean(r["steps"] for r in rs), 2),
               time=round(stt.mean(r["time"] for r in rs), 2), read_p90=sorted(r["read"] for r in rs)[int(0.9 * len(rs))])
    return out
R["fleet"] = {}; R["chain"] = {}
for g in (0.0, 0.03, 0.06):
    mk = lambda seed: LongStandIn(p0=0.03, grow=g, seed=seed)
    one = [single(job(FLEET_JOB, "fleet"), mk(i)) for i in range(N)]
    t2 = [run_team(FLEET_JOB, 2, lambda w, i=i: mk(1000 * i + w)) for i in range(N)]
    t6 = [run_team(FLEET_JOB, 6, lambda w, i=i: mk(1000 * i + w)) for i in range(N)]
    R["fleet"][str(g)] = {"one agent": summ(one), "2 workers": summ(t2), "6 workers": summ(t6)}
    c1 = [single(CHAIN_ONE, mk(i)) for i in range(N)]
    c3 = [chain_team(lambda k, i=i: mk(1000 * i + k)) for i in range(N)]
    R["chain"][str(g)] = {"one agent": summ(c1), "3 workers": summ(c3)}
    if g == 0.03: KEEP = dict(one=one, t2=t2, t6=t6, c1=c1, c3=c3)
# same word budget: what share finish right within B words read
R["budget"] = {}
for B in (6000, 8000, 10000):
    R["budget"][str(B)] = {k: round(stt.mean(r["ok"] and r["read"] <= B for r in v), 4) for k, v in KEEP.items()}
# clean runs (no slips): calls, words read, steps in sequence
z = lambda seed: LongStandIn(p0=0, grow=0, seed=seed)
R["clean"] = dict(fleet_one=single(job(FLEET_JOB), z(0)), fleet_6=run_team(FLEET_JOB, 6, z), chain_one=single(CHAIN_ONE, z(0)), chain_3=chain_team(z))
for k in R["clean"]: R["clean"][k] = {a: R["clean"][k][a] for a in ("ok", "read", "steps", "time")}
R["calls"] = dict(fleet=len(job(FLEET_JOB)["plan"]), chain=len(CHAIN_ONE["plan"]))
# longer instructions: every worker reads the whole prompt again
R["prompt"] = {}
for pw in (180, 600, 1500):
    mk = lambda seed: LongStandIn(p0=0.03, grow=0.03, prompt_words=pw, seed=seed)
    one = [run(job(FLEET_JOB), mk(i), max_steps=100, prompt_words=pw)["read"] for i in range(500)]
    t6 = [run_team(FLEET_JOB, 6, lambda w, i=i: mk(1000 * i + w), prompt_words=pw)["read"] for i in range(500)]
    t2 = [run_team(FLEET_JOB, 2, lambda w, i=i: mk(1000 * i + w), prompt_words=pw)["read"] for i in range(500)]
    R["prompt"][str(pw)] = {"one agent": round(stt.mean(one)), "2 workers": round(stt.mean(t2)), "6 workers": round(stt.mean(t6))}
# flight recorder: record failed team runs, replay them without the model, find the first worker that went wrong
rec, same, first_bad, sizes, slips = 0, 0, {}, [], {}
for i in range(4000):
    lines = []; r = run_team(FLEET_JOB, 6, lambda w, i=i: LongStandIn(p0=0.03, grow=0.03, seed=77000 + 1000 * i + w), lines=lines)
    if r["ok"]: continue
    rec += 1; sizes.append(sum(len(l) + 1 for l in lines))
    rp = run_team(FLEET_JOB, 6, lambda w, lines=lines: Replay(lines, f"worker {w + 1}"))
    same += rp["answer"] == r["answer"] and [x["trace"] for x in rp["runs"]] == [x["trace"] for x in r["runs"]]
    bad = [w for w, x in enumerate(r["runs"]) if not job_ok(job(FLEET_JOB[3 * w:3 * w + 3]), x["answer"])]
    first_bad[str(len(bad))] = first_bad.get(str(len(bad)), 0) + 1
    for w in bad:
        for kind, what in r["runs"][w]["trace"]:
            if kind in ("not JSON", "unknown tool", "bad args", "tool error"): slips[kind] = slips.get(kind, 0) + 1
        slips["wrong answer"] = slips.get("wrong answer", 0) + 1
    if rec == 200: break
R["recorder"] = dict(failed_runs=rec, replayed_identical=same, bytes_mean=round(stt.mean(sizes)), bytes_max=max(sizes), workers_wrong=first_bad, events_in_bad_workers=slips)
json.dump(R, open("l68/r.json", "w"), indent=1)
print(json.dumps(R, indent=1))
