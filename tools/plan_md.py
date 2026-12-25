"""Writes the lesson plan as Markdown: python3 tools/plan_md.py > lesson-plan.md"""
import os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from plan import LESSONS, STATUS, STAGE_NAMES, DRIVE_REFRESH, REVIEW_NOTES, REVIEW_STAGE_NOTES, PROJECTS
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
out += ["", "## Optional stage projects", "",
        "One small build at the end of each stage, an hour or two, unmarked, that reuses the stage and feeds agentRAG. Stages 1 to 6 are live; each later stage gets its project when the stage is written. Stage 13 is itself the project.", "",
        "| Stage | Project | What you build | Status |", "|---|---|---|---|"]
import glob as _g
for s_, (name, what) in sorted(PROJECTS.items()):
    live_p = _g.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "projects", f"stage-{s_}-*", "index.html"))
    out.append(f"| {s_} | {name} | {what} | {'live' if live_p else 'planned'} |")
out += ["", "## Changes for planned lessons, from the course review", "",
        "From the Dec 24 review (review/modernise-plan.md, sections B5 and C). Figures and versions in the review are checked again at their source when each lesson is built.", ""]
for n, note in sorted(REVIEW_NOTES.items()):
    t = next(l[2] for l in LESSONS if l[0] == n)
    out.append(f"- **Lesson {n}, {t}:** {note}")
for s_, note in sorted(REVIEW_STAGE_NOTES.items()):
    out.append(f"- **Stage {s_}:** {note}")
out += ["", "## Drive copies waiting for a new upload", "",
        "Notebooks already in Drive that were corrected later in the repo. The list is put to you once, as a batch, before new copies go up and the old ones go to Drive's bin.", ""]
if DRIVE_REFRESH:
    out += ["| Lessons | Changed | What changed | Your answer |", "|---|---|---|---|"]
    for ls, when, what, ans in DRIVE_REFRESH:
        out.append(f"| {', '.join(map(str, ls))} | {when} | {what} | {ans} |")
else:
    out.append("None. On Dec 25, at your word, Lessons 1 to 30 were replaced in Drive (30 old copies to the bin) and Lessons 31 to 44, both paper notebooks and the Stage 1 to 7 projects were added.")
print("\n".join(out))
