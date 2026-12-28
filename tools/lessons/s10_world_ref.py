"""Stage 10 kit: the drone workshop (tools and tasks), a stand-in model with a stated error profile, and the plain agent loop."""
import json, re, ast, math, random, time
import numpy as np
from collections import Counter
# ---------- the workshop: six drones and their logs
FLEET = {
 "d1": dict(model="x500", hours=212.5, cycles=148, motor_temp=61, fault=None),
 "d2": dict(model="x500", hours=388.0, cycles=271, motor_temp=74, fault="bearing wear, motor 3"),
 "d3": dict(model="f450", hours=97.0, cycles=63, motor_temp=58, fault=None),
 "d4": dict(model="f450", hours=301.5, cycles=226, motor_temp=69, fault="cracked propeller"),
 "d5": dict(model="x500", hours=455.0, cycles=294, motor_temp=77, fault=None),
 "d6": dict(model="f450", hours=19.5, cycles=12, motor_temp=55, fault=None)}
MAX_CYCLES = 300
PARTS = {"x500": ["4 motors", "4 propellers", "flight controller", "battery", "GPS", "camera gimbal"],
         "f450": ["4 motors", "4 propellers", "flight controller", "battery", "GPS"]}
PARAMS = {d: {"max_tilt": 35, "return_altitude": 30} for d in FLEET}
FIELDS = ["model", "hours", "cycles", "motor_temp", "fault"]
# ---------- tools: what each one does, and the shape of its arguments
SCHEMAS = {
 "log":    dict(desc="Read one field from a drone's log.", args={"drone": "drone id, d1 to d6", "field": "one of " + ", ".join(FIELDS)}, types={"drone": str, "field": str}),
 "calc":   dict(desc="Work out an arithmetic expression.", args={"expression": "numbers with + - * / ( )"}, types={"expression": str}),
 "search": dict(desc="Search the course notes; returns the three best passages.", args={"query": "words to search for"}, types={"query": str}),
 "parts":  dict(desc="List the parts of a drone model.", args={"model": "x500 or f450"}, types={"model": str}),
 "set_param": dict(desc="Change a flight setting on a drone (needs a person's approval).", args={"drone": "drone id", "name": "max_tilt or return_altitude", "value": "a number"}, types={"drone": str, "name": str, "value": (int, float)}, side_effect=True)}
class ToolError(Exception): pass
def safe_calc(expression):
    """Arithmetic only: the expression is parsed and only numbers and + - * / ( ) are allowed, never names or calls."""
    tree = ast.parse(expression, mode="eval")
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
        raise ToolError("only numbers and + - * / ( ) are allowed")
    return round(ev(tree), 6)
OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
SEARCH = None                                     # set by use_search(chunks, bm25)
def use_search(chunks, bm):
    global SEARCH; SEARCH = (chunks, bm)
def tool_log(drone, field):
    if drone not in FLEET: raise ToolError(f"no drone called {drone!r}; drones are d1 to d6")
    if field not in FIELDS: raise ToolError(f"no field {field!r}; fields are " + ", ".join(FIELDS))
    v = FLEET[drone][field]; return "none" if v is None else v
def tool_search(query):
    C, bm = SEARCH; top = np.argsort(-bm.scores(query))[:3]
    return [dict(lesson=C[i]["doc"], text=C[i]["text"]) for i in top]
def tool_parts(model):
    if model not in PARTS: raise ToolError(f"no model {model!r}; models are x500 and f450")
    return PARTS[model]
def tool_set_param(drone, name, value):
    if drone not in FLEET or name not in PARAMS[drone]: raise ToolError("unknown drone or setting")
    PARAMS[drone][name] = value; return f"{drone} {name} set to {value}"
TOOLS = {"log": tool_log, "calc": lambda expression: safe_calc(expression), "search": tool_search, "parts": tool_parts, "set_param": tool_set_param}
# ---------- tasks with known answers; each has the calls a careful agent would make
def make_tasks(Q=None, seed=10):
    rng = random.Random(seed); T = []
    ds = sorted(FLEET)
    for d in ds:                                                      # one call
        f = rng.choice(["hours", "cycles", "motor_temp"])
        T.append(dict(id=f"look-{d}", kind="lookup", text=f"What is the {f.replace('_', ' ')} of drone {d}?",
                      plan=[("log", {"drone": d, "field": f})], answer=lambda obs: obs[0], truth=FLEET[d][f]))
    for d in ds:                                                      # two calls
        T.append(dict(id=f"left-{d}", kind="compute", text=f"How many battery cycles does drone {d} have left before the limit of {MAX_CYCLES}?",
                      plan=[("log", {"drone": d, "field": "cycles"}), ("calc", lambda obs: {"expression": f"{MAX_CYCLES} - {obs[0]}"})],
                      answer=lambda obs: obs[1], truth=MAX_CYCLES - FLEET[d]["cycles"]))
    for a, b in [("d1", "d2"), ("d3", "d4"), ("d5", "d6"), ("d2", "d4"), ("d1", "d5"), ("d3", "d6")]:   # two calls, then a judgement
        T.append(dict(id=f"cmp-{a}{b}", kind="compare", text=f"Which has flown more hours, drone {a} or drone {b}?",
                      plan=[("log", {"drone": a, "field": "hours"}), ("log", {"drone": b, "field": "hours"})],
                      answer=lambda obs, a=a, b=b: a if obs[0] > obs[1] else b, truth=a if FLEET[a]["hours"] > FLEET[b]["hours"] else b))
    for k in (2, 3, 4, 6):                                            # k + 1 calls
        for start in (0, 2):
            group = [ds[(start + i) % 6] for i in range(k)]
            T.append(dict(id=f"sum{k}-{start}", kind="aggregate", text="What is the total flight hours of drones " + ", ".join(group) + "?",
                          plan=[("log", {"drone": d, "field": "hours"}) for d in group] + [("calc", lambda obs, k=k: {"expression": " + ".join(str(o) for o in obs[:k])})],
                          answer=lambda obs, k=k: obs[k], truth=round(sum(FLEET[d]["hours"] for d in group), 6)))
    if Q:                                                             # course questions: search, then answer from the passages
        for q in Q[:12]:
            T.append(dict(id="q-" + q["qid"], kind="search", text=q["question"], plan=[("search", {"query": q["question"]})],
                          answer=lambda obs, q=q: q["answer"] if any(q["answer"] in p["text"] for p in obs[0]) else "not found", truth=q["answer"]))
    return T
def correct(task, got):
    t = task["truth"]
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        try: return abs(float(got) - t) < 1e-6
        except (TypeError, ValueError): return False
    return str(got).strip().lower() == str(t).strip().lower()
# ---------- the stand-in model: follows the careful plan, but slips with a stated probability
SLIPS = {"bad_json": 0.30, "unknown_tool": 0.15, "bad_args": 0.25, "repeat": 0.15, "early_stop": 0.15}
class StandIn:
    """Not a language model. It knows each task's careful plan and follows it, except that on any step it slips with
    probability p_slip, in one of five ways seen in real agents (SLIPS). After an error message it gets the next step
    right with probability p_fix_clear if the message says what was wrong and how to fix it, or p_fix_bare if it only says
    'error'. Every number this course reports with it measures the harness around it, under these stated rates."""
    def __init__(s, p_slip=0.10, p_fix_clear=0.90, p_fix_bare=0.50, slips=SLIPS, sticky=0.0, seed=0):
        s.p, s.fc, s.fb, s.slips, s.sticky, s.rng = p_slip, p_fix_clear, p_fix_bare, slips, sticky, random.Random(seed)
    def start(s, task): s.task, s.k, s.obs, s.last_ok, s.last_call, s.looping = task, 0, [], None, None, False
    def __call__(s, last_result=None, last_error=None, clear=True):
        """last_result: the result of the previous call (None at the start); last_error: the error text, if it failed."""
        t = s.task; rng = s.rng
        if last_result is not None and s.last_ok:                         # the careful step worked: move on
            s.obs.append(last_result); s.k += 1
        if s.looping and rng.random() < s.sticky:                          # stuck: the same call again
            s.last_ok = False; return s.last_call
        s.looping = False
        slip_p = s.p
        if last_error is not None:                                          # after an error, how likely is a fix?
            slip_p = 1 - (s.fc if clear else s.fb)
        if rng.random() < slip_p:
            kind = rng.choices(list(s.slips), weights=list(s.slips.values()))[0]
            s.last_ok = False
            if kind == "bad_json": return "I will look that up in the log now."
            if kind == "unknown_tool": return json.dumps({"tool": "lookup", "args": {"id": "?"}})
            if kind == "repeat" and s.last_call: s.last_ok = False; s.looping = True; return s.last_call
            if kind == "early_stop": return json.dumps({"answer": "about 100"})
            if s.k < len(t["plan"]):                                        # bad_args: right tool, broken arguments
                name, args = t["plan"][s.k]; args = args(s.obs) if callable(args) else dict(args)
                if "drone" in args: args["drone"] = args["drone"].replace("d", "drone ")
                elif "expression" in args: args["expression"] = "the sum of " + args["expression"]
                elif "query" in args: args = {"q": args["query"]}
                return json.dumps({"tool": name, "args": args})
            return json.dumps({"answer": "not sure"})
        s.last_ok = True
        if s.k < len(t["plan"]):
            name, args = t["plan"][s.k]; args = args(s.obs) if callable(args) else dict(args)
            s.last_call = json.dumps({"tool": name, "args": args}); return s.last_call
        return json.dumps({"answer": t["answer"](s.obs)})
# ---------- the plain agent loop
def words(x): return len(str(x).split())
def run(task, model, max_steps=12, clear_errors=True, check_args=True, prompt_words=180, log=None):
    """One task, start to finish. Returns a record of what happened. The model sees the whole conversation every step,
    so the words it reads grow with every step (prompt_words is the size of the instructions and tool list)."""
    model.start(task); ctx = prompt_words + words(task["text"]); read = 0
    result = err = None; steps = []
    for step in range(1, max_steps + 1):
        read += ctx
        out = model(result, err, clear_errors); ctx += words(out); result = err = None
        try:
            msg = json.loads(out)
        except json.JSONDecodeError:
            err = ("Your reply was not JSON. Reply with {\"tool\": name, \"args\": {...}} or {\"answer\": ...}." if clear_errors else "error")
            steps.append(("not JSON", out)); ctx += words(err); continue
        if "answer" in msg:
            steps.append(("answer", msg["answer"]))
            return dict(ok=correct(task, msg["answer"]), steps=step, answer=msg["answer"], read=read, context=ctx, trace=steps, stopped="answer")
        name, args = msg.get("tool"), msg.get("args", {})
        if name not in TOOLS:
            err = (f"There is no tool {name!r}. Tools: " + ", ".join(SCHEMAS) + "." if clear_errors else "error")
            steps.append(("unknown tool", name)); ctx += words(err); continue
        if check_args:
            want = SCHEMAS[name]["args"]
            if set(args) != set(want):
                err = (f"{name} takes " + ", ".join(want) + "." if clear_errors else "error"); steps.append(("bad args", args)); ctx += words(err); continue
        try:
            result = TOOLS[name](**args); steps.append((name, args))
        except (ToolError, TypeError, SyntaxError, ZeroDivisionError) as e:
            err = (f"{name} failed: {e}" if clear_errors else "error"); steps.append(("tool error", str(e))); ctx += words(err); continue
        ctx += words(json.dumps(result, default=str))
    return dict(ok=False, steps=max_steps, answer=None, read=read, context=ctx, trace=steps, stopped="budget")
