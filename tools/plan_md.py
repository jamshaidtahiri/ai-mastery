"""Writes the lesson plan as Markdown: python3 tools/plan_md.py > lesson-plan.md"""
import re, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from plan import LESSONS, STATUS, STAGE_NAMES
SITE = "https://jamshaidtahiri.github.io/ai-mastery/"
src = open(os.path.join(os.path.dirname(__file__), "..", "concept-map", "index.html")).read()
topics = dict((m[0], m[2].replace("\\n", " ")) for m in re.findall(r'\["([^"]+)",(\d+),"([^"]+)"', src[src.index("const N=["):src.index("];", src.index("const N=["))]))
covered = [t for l in LESSONS for t in l[4]]
missing = [t for t in topics if t not in covered]
assert not missing, missing
assert all(t in topics for t in covered)
out = ["# Lesson plan · From the dot product to Agentic AI", "",
       f"{len(LESSONS)} lessons cover all {len(topics)} topics of the concept map. Built from `tools/plan.py`; regenerate with `python3 tools/plan_md.py`.",
       "", "Status: **live** = page deployed and checked · **building** = a session is on it · **planned** = not started.",
       "Extras: edge = edge corner (CPU speed and memory, what quantisation changes), paper = paper walk-through with a re-implementation notebook, sec = security corner.", ""]
live = sum(1 for l in LESSONS if STATUS.get(l[0]) == "live")
out.append(f"Progress: {live} of {len(LESSONS)} lessons live.")
for s in range(1, 14):
    out += ["", f"## Stage {s} · {STAGE_NAMES[s-1]}", "", "| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |", "|---|---|---|---|---|---|---|"]
    for n, slug, title, st, tids, needs, read, ex in LESSONS:
        if st != s: continue
        stt = STATUS.get(n, "planned")
        name = f"[{title}]({SITE}lessons/{slug}/)" if stt == "live" else title
        out.append(f"| {n} | {name} | {', '.join(topics[t] for t in tids)} | {needs} | {read} | {ex.replace('paper:', 'paper: ')} | {stt} |")
print("\n".join(out))
