"""Stage 10 project · An agent with three tools that stops when it should. Reference run (Intel Xeon 2.80 GHz, plain Python, the answers in
this file in order): REFNOTE"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps
from lessons import s10common as K

HERE = os.path.dirname(__file__)
RF = json.load(open(os.path.join(HERE, "proj10_results.json"))) if os.path.exists(os.path.join(HERE, "proj10_results.json")) else None
L = lambda n, s: f"../../lessons/{n}/"
L60, L61, L62, L65, L66 = L("60-agent-loop", 0), L("61-tool-use", 0), L("62-agent-harness", 0), L("65-reflection", 0), L("66-agent-evaluation", 0)

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>One agent, built from every lesson of Stage 10, then measured as Lesson 66 taught: a <a href="{L60}">loop</a> with three tools (the drone log, a safe calculator and search over the course notes), a <a href="{L61}">gate</a> that checks every call against a schema, <a href="{L62}">stop rules</a> for steps, words and repeats, an <a href="{L65}">answer check</a> before anything is accepted, and a <a href="{L66}">trace</a> of every run.</p>
  <p>The model is the course’s stand-in, made harder than in the lessons: it slips on 15% of steps, and once it repeats a call it tends to keep repeating. The question to answer at the end: <i>how often is my agent right every time, what does each part I added buy, and why do the runs that still fail, fail?</i></p>
  <ul>
   <li><b>Time:</b> an hour or two. Optional, with no marks.</li>
   <li><b>Uses:</b> the loop (Lesson 60), schemas (Lesson 61), stop rules (Lesson 62), the answer check (Lesson 65), pass^k and traces (Lesson 66).</li>
   <li><b>Runs:</b> in your browser, in Colab or offline. Plain Python and NumPy. The last cell of Lesson 60’s notebook shows how to swap in a real open-weight model on Colab.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>Three tools and their schemas:</b> the schema for search, beside the two given.</li>
   <li><b>The gate:</b> refuse an unknown tool or arguments that break the schema, with a message that says what to fix.</li>
   <li><b>Stop on repeats:</b> an identical call gets an error, not the same result again.</li>
   <li><b>Check the answer:</b> accept an answer only if the tool results support it.</li>
   <li><b>Measure over runs:</b> pass@1 and pass^4 over ten runs a task, with and without your parts.</li>
   <li><b>Read the traces:</b> sort the failed runs by why they failed.</li>
  </ol>
  <p>The loop itself is given, with a place for each part you write. Until a step is done, the loop runs without that part, so you can measure what each one adds. The one exception is the gate: without yours, the loop still refuses a tool name it does not know, since it has nothing to call, but it lets any arguments through. Your gate adds the argument checks.</p>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>Your agent has a pass@1 and a pass^4 over ten runs of each of the 38 tasks, with and without your four parts, and you can say which part bought the most.</li>
   <li>Every failed run has a reason, read from its trace, and you know which reason to fix next.</li>
   <li>No run stops on anything but an answer or one of your three stop rules.</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>REFTEXT</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body='''
  <ul>
   <li>On Colab, swap the stand-in for Qwen2.5-0.5B-Instruct as in Lesson 60’s last cell and run the same measurement. Which failures does a real model add?</li>
   <li>Add Lesson 61’s approval gate and a fourth tool that changes a setting, then plant an instruction in a search passage as Lesson 66 did. Write a path check, a rule over each trace that flags a settings change the task never asked for (Lesson 66, section 4). Does it catch the planted instruction when the outcome check does not?</li>
   <li>Write plan-and-execute (Lesson 64) for the totals and compare its pass^4 and words with your loop’s.</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

SETUP = K.KIT + '''
import math, re
from collections import Counter
TYPES = {"string": str, "number": (int, float), "object": dict}
def check(schema, args):
    """Lesson 61's checker: a list of plain-words problems; empty means the arguments fit the schema."""
    out = []
    if not isinstance(args, dict): return ["arguments must be an object"]
    for k in schema.get("required", []):
        if k not in args: out.append(f"missing {k}")
    for k, v in args.items():
        p = schema["properties"].get(k)
        if p is None:
            if schema.get("additionalProperties") is False: out.append(f"unexpected argument {k}")
            continue
        if not isinstance(v, TYPES[p["type"]]) or isinstance(v, bool): out.append(f"{k} must be a {p['type']}, got {type(v).__name__} {v!r}"); continue
        if "enum" in p and v not in p["enum"]: out.append(f"{k} must be one of " + ", ".join(map(str, p["enum"])) + f", got {v!r}")
        if "maxLength" in p and len(v) > p["maxLength"]: out.append(f"{k} is longer than {p['maxLength']} characters")
    return out
class Listener(StandIn):
    """The stand-in of Lesson 62: told plainly that it is repeating itself, it breaks out with probability 0.7."""
    def __call__(s, last_result=None, last_error=None, clear=True):
        if last_error and last_error.startswith("You already") and s.rng.random() < 0.7: s.looping = False
        return super().__call__(last_result, last_error, clear)
def model(seed=10): return Listener(p_slip=0.15, sticky=0.6, seed=seed)     # harder than in the lessons
HOOKS = {}                                         # each step adds one part: gate, repeat, support
def agent_run(task, m, max_steps=12, max_words=4000, use=("gate", "repeat", "support")):
    """The loop. Each part you write is used only once it exists and only if named in use."""
    def hook(k):                                   # a part still holding ... in its body is treated as not written yet
        f = HOOKS.get(k) if k in use else None
        if f is None: return None
        def safe(*a):
            v = f(*a)
            return {"gate": None, "repeat": None, "support": True}[k] if v is Ellipsis else v
        return safe
    m.start(task); ctx = 180 + words(task["text"]); read = 0; res = err = None; seen = {}; trace = []; results = []
    for step in range(1, max_steps + 1):
        if read + ctx > max_words: return dict(ok=False, steps=step - 1, read=read, stopped="words", trace=trace)
        read += ctx; out = m(res, err, True); ctx += words(out); res = err = None
        try: msg = json.loads(out)
        except json.JSONDecodeError:
            err = 'Reply with JSON: {"tool": name, "args": {...}} or {"answer": ...}.'; trace.append(("not JSON", out)); ctx += words(err); continue
        if not isinstance(msg, dict): err = "Reply with one JSON object."; trace.append(("not JSON", out)); ctx += words(err); continue
        if "answer" in msg:
            if hook("support") and not hook("support")(task, msg["answer"], results):
                err = "Your answer is not supported by any tool result. Check what the task needs and continue."; trace.append(("unsupported", msg["answer"])); ctx += words(err); continue
            trace.append(("answer", msg["answer"]))
            return dict(ok=correct(task, msg["answer"]), steps=step, read=read, stopped="answer", trace=trace)
        name, args = msg.get("tool"), msg.get("args", {})
        problems = hook("gate")(name, args) if hook("gate") else None
        if problems: err = f"{name}: " + "; ".join(problems); trace.append(("refused", problems)); ctx += words(err); continue
        if problems is None and name not in TOOLS3: err = "error"; trace.append(("refused", ["unknown tool"])); ctx += words(err); continue
        if hook("repeat"):
            e = hook("repeat")(seen, out)
            if e: err = e; trace.append(("repeat", name)); ctx += words(err); continue
        try:
            res = TOOLS3[name](**args); results.append(res); trace.append((name, args)); ctx += words(json.dumps(res, default=str))
        except (ToolError, TypeError, SyntaxError, ZeroDivisionError) as e:
            err = f"{name} failed: {e}"; trace.append(("tool error", str(e))); ctx += words(err)
    return dict(ok=False, steps=max_steps, read=read, stopped="steps", trace=trace)
print("The loop is ready; HOOKS is empty, so for now it runs with no gate, no repeat rule and no answer check.")'''

STEPS = [
("three tools and their schemas",
 "Two schemas are given. Write the one for `search`: an object with one argument, `query`, a string of at most 300 characters, required, and nothing else allowed.",
'''SCHEMA3 = {
 "log": {"type": "object", "properties": {"drone": {"type": "string", "enum": sorted(FLEET)}, "field": {"type": "string", "enum": FIELDS}}, "required": ["drone", "field"], "additionalProperties": False},
 "calc": {"type": "object", "properties": {"expression": {"type": "string", "maxLength": 200}}, "required": ["expression"], "additionalProperties": False},
 "search": ...,
}
TOOLS3 = {n: TOOLS[n] for n in SCHEMA3}

print(check(SCHEMA3["search"], {"query": "what is a dot product"}), check(SCHEMA3["search"], {"q": "x"}))''',
'''try:
    s = SCHEMA3["search"]
    ok = (check(s, {"query": "what is a dot product"}) == [] and len(check(s, {"q": "x"})) == 2 and check(s, {"query": 5})
          and check(s, {"query": "x" * 301}) and s.get("additionalProperties") is False and set(TOOLS3) == {"log", "calc", "search"})
    if ok:
        print("Right: one string argument, required, with a length limit and nothing extra. Three tools, each with a schema the gate can check.")
    else:
        print("Not yet. {'type': 'object', 'properties': {'query': {'type': 'string', 'maxLength': 300}}, 'required': ['query'], 'additionalProperties': False}.")
except (TypeError, AttributeError, KeyError, NameError):
    print("Not yet: run the cell above first, then replace the ... with a schema like the other two.")''',
'''SCHEMA3 = {
 "log": {"type": "object", "properties": {"drone": {"type": "string", "enum": sorted(FLEET)}, "field": {"type": "string", "enum": FIELDS}}, "required": ["drone", "field"], "additionalProperties": False},
 "calc": {"type": "object", "properties": {"expression": {"type": "string", "maxLength": 200}}, "required": ["expression"], "additionalProperties": False},
 "search": {"type": "object", "properties": {"query": {"type": "string", "maxLength": 300}}, "required": ["query"], "additionalProperties": False},
}
TOOLS3 = {n: TOOLS[n] for n in SCHEMA3}'''),
("the gate",
 "Write `gate(name, args)`: a list of problems in plain words. For a tool not in `TOOLS3`, one problem that names the tools there are; otherwise whatever `check` says about the arguments. Then add it to `HOOKS`.",
'''def gate(name, args):
    return ...

HOOKS["gate"] = gate
print(gate("lookup", {}), gate("log", {"drone": "drone 3", "field": "cycles"}), gate("calc", {"expression": "300 - 63"}))''',
'''try:
    ok = (len(gate("lookup", {})) == 1 and "log" in gate("lookup", {})[0] and gate("calc", {"expression": "300 - 63"}) == []
          and gate("log", {"drone": "drone 3", "field": "cycles"}) and gate("search", {"q": "x"}) and HOOKS.get("gate") is gate)
    if ok:
        m = model(); r = agent_run(TASK["left-d3"], m)
        print(f"Right: unknown tools and broken arguments now come back as errors the model can act on. A traced run: {[k for k, _ in r['trace']]}.")
    else:
        print("Not yet. If name not in TOOLS3: return [f'no tool named {name!r}; tools are ' + ', '.join(TOOLS3)]. Otherwise return check(SCHEMA3[name], args).")
except (TypeError, AttributeError, KeyError, NameError):
    print("Not yet: finish step 1 first, then return a list.")''',
'''def gate(name, args):
    if name not in TOOLS3: return [f"no tool named {name!r}; tools are " + ", ".join(TOOLS3)]
    return check(SCHEMA3[name], args)

HOOKS["gate"] = gate'''),
("stop on repeats",
 "Write `repeat_rule(seen, out)`: count the reply `out` in the dict `seen` (as the parsed call written with sorted keys, so spacing and order do not matter). The first time, return `None`; after that, return the error \"You already made this exact call; its result is above. Do something different.\"",
'''def repeat_rule(seen, out):
    key = json.dumps(json.loads(out), sort_keys=True)
    ...

HOOKS["repeat"] = repeat_rule
s = {}; print(repeat_rule(s, '{"tool": "log", "args": {"drone": "d1", "field": "hours"}}'), repeat_rule(s, '{"args": {"field": "hours", "drone": "d1"}, "tool": "log"}'))''',
'''try:
    s = {}; a = repeat_rule(s, '{"tool": "log", "args": {"drone": "d1", "field": "hours"}}'); b = repeat_rule(s, '{"args": {"field": "hours", "drone": "d1"}, "tool": "log"}')
    c = repeat_rule(s, '{"tool": "log", "args": {"drone": "d2", "field": "hours"}}')
    if a is None and c is None and isinstance(b, str) and b.startswith("You already") and HOOKS.get("repeat") is repeat_rule:
        print("Right: the second identical call gets an error instead of the same result. With the word budget of 4,000 and the step budget of 12, that is all three of Lesson 62's stop rules.")
    else:
        print("Not yet. seen[key] = seen.get(key, 0) + 1; return None if seen[key] == 1, else the error text, which must start with 'You already'.")
except (TypeError, AttributeError, ValueError):
    print("Not yet: return None or the error text.")''',
'''def repeat_rule(seen, out):
    key = json.dumps(json.loads(out), sort_keys=True)
    seen[key] = seen.get(key, 0) + 1
    return None if seen[key] == 1 else "You already made this exact call; its result is above. Do something different."

HOOKS["repeat"] = repeat_rule'''),
("check the answer",
 "Write `supported(task, answer, results)` from Lesson 65, in three rules: a number equal to a numeric result; for a search task, an answer found in a passage's text; for a comparison, a drone named in the task, after at least one log was read. Then add it to `HOOKS`.",
'''def supported(task, answer, results):
    if any(isinstance(r, (int, float)) and correct(dict(truth=r), answer) for r in results): return True
    if task["kind"] == "search": return ...
    if task["kind"] == "compare": return ...
    return False

HOOKS["support"] = supported
print(supported(TASK["left-d3"], 237, [63, 237]), supported(TASK["left-d3"], "about 100", [63]))''',
'''try:
    q = [t for t in T if t["kind"] == "search"][0]; ps = tool_search(q["text"])
    cmp = TASK["cmp-d1d2"]
    ok = (supported(TASK["left-d3"], 237, [63, 237]) is True and supported(TASK["left-d3"], "about 100", [63]) is False
          and bool(supported(cmp, "d2", [212.5, 388.0])) is True and bool(supported(cmp, "d9", [212.5])) is False and bool(supported(cmp, "d1", [])) is False
          and bool(supported(q, q["truth"], [ps])) == any(q["truth"].lower() in p["text"].lower() for p in ps) and bool(supported(q, "about 100", [ps])) is False
          and HOOKS.get("support") is supported)
    if ok:
        print("Right: early guesses are now sent back. Note what it cannot do: a comparison is accepted if the drone was named and a log was read, even if it is the wrong drone.")
    else:
        print("Not yet. Search: any(str(answer).lower() in p['text'].lower() for r in results if isinstance(r, list) for p in r). Compare: str(answer) in re.findall(r'\\\\bd[1-6]\\\\b', task['text']) and len(results) > 0.")
except (TypeError, AttributeError, KeyError, IndexError):
    print("Not yet: finish the two ... and return True or False.")''',
'''def supported(task, answer, results):
    if any(isinstance(r, (int, float)) and correct(dict(truth=r), answer) for r in results): return True
    if task["kind"] == "search": return any(str(answer).lower() in p["text"].lower() for r in results if isinstance(r, list) for p in r)
    if task["kind"] == "compare": return str(answer) in re.findall(r"\\bd[1-6]\\b", task["text"]) and len(results) > 0
    return False

HOOKS["support"] = supported'''),
("measure over runs",
 "Write `measure(use, n=10, k=4)`: run every task n times with `agent_run(t, m, use=use)`, one model per setting with seed 66, and return pass@1, pass^k (Lesson 66's estimator C(c, k) / C(n, k), averaged over tasks) and the average words read. Then compare no parts against all four.",
'''def measure(use, n=10, k=4):
    m = model(66); cs = []; reads = []
    for t in T:
        rs = [agent_run(t, m, use=use) for _ in range(n)]
        cs.append(sum(r["ok"] for r in rs)); reads += [r["read"] for r in rs]
    return ...                                    # (pass@1, pass^k, average words read)

PARTS = [(), ("gate",), ("gate", "repeat"), ("gate", "repeat", "support")]
for use, (a, b, w) in [(u, measure(u)) for u in PARTS]: print(f"{' + '.join(use) or 'no parts':<24} pass@1 {a:.3f}  pass^4 {b:.3f}  words read {w:,.0f}")''',
'''try:
    a, b, w = measure(("gate", "repeat", "support"))
    m = model(66); cs = []; reads = []
    for t in T:
        rs = [agent_run(t, m, use=("gate", "repeat", "support")) for _ in range(10)]; cs.append(sum(r["ok"] for r in rs)); reads += [r["read"] for r in rs]
    want = (sum(cs) / (10 * len(T)), sum(math.comb(c, 4) / math.comb(10, 4) for c in cs) / len(T), sum(reads) / len(reads))
    if all(abs(x - y) < 1e-9 for x, y in zip((a, b, w), want)):
        print(f"Right: with all four parts, pass@1 {a:.3f} and pass^4 {b:.3f}. pass^4 is the number for an agent left to run on its own.")
    else:
        print("Not yet. pass@1 = sum(cs) / (n * len(T)); pass^k = mean of math.comb(c, k) / math.comb(n, k); words = sum(reads) / len(reads).")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: finish steps 1 to 4 first, then return three numbers.")''',
'''def measure(use, n=10, k=4):
    m = model(66); cs = []; reads = []
    for t in T:
        rs = [agent_run(t, m, use=use) for _ in range(n)]
        cs.append(sum(r["ok"] for r in rs)); reads += [r["read"] for r in rs]
    return sum(cs) / (n * len(T)), sum(math.comb(c, k) / math.comb(n, k) for c in cs) / len(T), sum(reads) / len(reads)

PARTS = [(), ("gate",), ("gate", "repeat"), ("gate", "repeat", "support")]
for use, (a, b, w) in [(u, measure(u)) for u in PARTS]: print(f"{' + '.join(use) or 'no parts':<24} pass@1 {a:.3f}  pass^4 {b:.3f}  words read {w:,.0f}")'''),
("read the traces",
 "Write `why_failed(task, r)` for a failed run: \"word budget\" or \"step budget\" if it stopped on one, \"search found no answer\" if it answered \"not found\", \"wrong drone\" for a wrong answer to a comparison, otherwise \"wrong answer\". Then sort every failed run of the full agent.",
'''def why_failed(task, r):
    if r["stopped"] == "words": return "word budget"
    ...

m = model(68); fails = Counter()
for t in T:
    for _ in range(10):
        r = agent_run(t, m)
        if not r["ok"]: fails[why_failed(t, r)] += 1
print(sum(fails.values()), "failed runs:", dict(fails.most_common()))''',
'''try:
    ok = True
    cases = [(TASK["left-d3"], dict(stopped="words", trace=[])), (TASK["left-d3"], dict(stopped="steps", trace=[])), (TASK["cmp-d1d2"], dict(stopped="answer", trace=[("answer", "d1")])),
             ([t for t in T if t["kind"] == "search"][0], dict(stopped="answer", trace=[("answer", "not found")])), (TASK["left-d3"], dict(stopped="answer", trace=[("answer", 5)]))]
    want = ["word budget", "step budget", "wrong drone", "search found no answer", "wrong answer"]
    ok = [why_failed(t, r) for t, r in cases] == want
    if ok:
        m = model(68); fails = Counter()
        for t in T:
            for _ in range(10):
                r = agent_run(t, m)
                if not r["ok"]: fails[why_failed(t, r)] += 1
        print(f"Right: {sum(fails.values())} failed runs: {dict(fails.most_common())}. The biggest group is what to fix next.")
    else:
        print("Not yet. Check r['stopped'] for 'words' and 'steps'; the last trace entry's value for 'not found'; task['kind'] == 'compare' for a wrong drone.")
except (TypeError, KeyError, IndexError):
    print("Not yet: return one of the five reasons as text.")''',
'''def why_failed(task, r):
    if r["stopped"] == "words": return "word budget"
    if r["stopped"] == "steps": return "step budget"
    last = r["trace"][-1][1] if r["trace"] else None
    if str(last) == "not found": return "search found no answer"
    if task["kind"] == "compare": return "wrong drone"
    return "wrong answer"

m = model(68); fails = Counter()
for t in T:
    for _ in range(10):
        r = agent_run(t, m)
        if not r["ok"]: fails[why_failed(t, r)] += 1
print(sum(fails.values()), "failed runs:", dict(fails.most_common()))'''),
]

NB_TOP = ("An optional project for the end of Stage 10, with no marks. Six steps, each with a check that explains what went wrong and a folded answer. "
          "The loop is given; you write its parts, and measure what each one buys.")
NOTEBOOK = [("md", "## The workshop, a harder stand-in, and the loop\n\nThe Stage 10 kit, Lesson 61's schema checker, and a loop with a place for each part you will write."),
            ("code", SETUP)] + project_steps(STEPS) + [
    ("md", "## Done?\n\nA summary of your agent. Then try the ideas on the project page: a real model on Colab, an approval gate under attack, or plan-and-execute."),
    ("code", '''try:
    a0, b0, w0 = measure(()); a, b, w = measure(("gate", "repeat", "support"))
    print(f"no parts:   pass@1 {a0:.3f}, pass^4 {b0:.3f}, {w0:,.0f} words a run")
    print(f"all parts:  pass@1 {a:.3f}, pass^4 {b:.3f}, {w:,.0f} words a run")
    stops = Counter(agent_run(t, model(1))["stopped"] for t in T for _ in range(5)); print("how runs ended:", dict(stops))
except (NameError, TypeError, ValueError, AttributeError) as e:
    print("Not finished yet: finish all six steps first.", type(e).__name__)'''),
]

LESSON = dict(
    num=10, slug="stage-10-three-tool-agent", stage=10, stage_name="Single agents: loops, tools and memory", concept="agenteval",
    title="An agent with three tools that stops when it should", short="A three-tool agent",
    lede="Stage 10 in one notebook: a loop with three tools, a schema gate, stop rules for steps, words and repeats, an answer check and traces, run ten times on each of 38 tasks and measured part by part.",
    minutes=120, needs="after Stage 10 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-10-three-tool-agent.ipynb", browser=True,
    nb_note="Runs in your browser with nothing installed; the first start downloads Python, so give it a minute. Plain Python and NumPy.",
    pip="numpy jupyterlab",
    nb_intro="Six steps from a bare loop to a measured agent. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("agent-loop", "agent loop"), ("json-schema", "JSON Schema"), ("step-budget", "step budget"), ("reflection", "reflection"), ("pass-hat-k", "pass^k"), ("agent-trace", "trace")],
    prev=("Lesson 66 · Agent evaluation and traces", "The last lesson of Stage 10.", "../../lessons/66-agent-evaluation/"),
    next=("Lesson 67 · State graphs, checkpoints and human approval", "Stage 11 starts here.", "../../lessons/67-state-graphs/"),
    next_text="On to Stage 11: agents written as state graphs with checkpoints and human approval, then several agents working together, and the frameworks that run them.",
    read=f'<a href="{L60}">Lesson 60</a>, <a href="{L62}">Lesson 62</a> and <a href="{L66}">Lesson 66</a>.',
)
if RF:
    for s in S:
        s["body"] = s["body"].replace("REFTEXT", RF["text"])
    __doc__ = __doc__.replace("REFNOTE", RF["note"])
