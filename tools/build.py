"""Build one lesson from its spec: python3 tools/build.py 02
Writes lessons/<slug>/index.html, lessons/<slug>/cheatsheet/index.html and notebooks/<notebook>.
Then run: python3 tools/glossary.py (terms), python3 tools/site_update.py (home, concept map, plan), python3 tools/check.py.
"""
import re, importlib, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import lessonkit as K
from answers import balance, check

arg = sys.argv[1]
if arg.startswith("s"):                             # s1: the optional project at the end of Stage 1
    n = arg[1:].zfill(2)
    spec = importlib.import_module(f"lessons.proj{n}")
    L = spec.LESSON; L["kind"] = "project"; L.setdefault("quiz", {"final": []})
    out = os.path.join(ROOT, "projects", L["slug"]); os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "index.html"), "w").write(K.lesson_page(L))
    L["nb_top"] = spec.NB_TOP
    open(os.path.join(ROOT, "notebooks", L["notebook"]), "w").write(K.notebook(L, spec.NOTEBOOK))
    sys.exit(print("built projects/" + L["slug"], "and", L["notebook"]))
paper = arg.startswith("p")                         # p31: the paper walk-through that goes with Lesson 31
n = arg[1:].zfill(2) if paper else arg.zfill(2)
spec = importlib.import_module(f"lessons.p{n}" if paper else f"lessons.l{n}")
L = spec.LESSON
L["quiz"] = balance(L["quiz"], seed=(2000 if paper else 1000) + int(re.sub(r"\D", "", n)) + (500 if n.endswith("b") else 0))   # spread the right answers over A to D
for p in check(L["quiz"]):
    sys.exit("answer spread: " + p)
if paper:                                           # papers/<slug>/: same depth as lessons/<slug>/, no cheat sheet
    L["kind"] = "paper"
    out = os.path.join(ROOT, "papers", L["slug"]); os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "index.html"), "w").write(K.lesson_page(L))
    L["nb_top"] = spec.NB_TOP
    open(os.path.join(ROOT, "notebooks", L["notebook"]), "w").write(K.notebook(L, spec.NOTEBOOK))
    sys.exit(print("built papers/" + L["slug"], "and", L["notebook"]))
for key in ("prev", "next"):   # link a neighbour only once its page exists; otherwise show "coming next"
    v = L.get(key)
    if v and v[2] and not os.path.exists(os.path.normpath(os.path.join(ROOT, "lessons", L["slug"], v[2], "index.html"))):
        L[key] = (v[0], v[1], None)
out = os.path.join(ROOT, "lessons", L["slug"])
os.makedirs(os.path.join(out, "cheatsheet"), exist_ok=True)
open(os.path.join(out, "index.html"), "w").write(K.lesson_page(L))
c1 = open(os.path.join(ROOT, "lessons", "01-vectors", "cheatsheet", "index.html")).read()
css = c1[c1.index("<style>") + 7:c1.index("</style>")].strip()
open(os.path.join(out, "cheatsheet", "index.html"), "w").write(K.cheat_page(L, spec.CHEAT, css))
L["nb_top"] = spec.NB_TOP
open(os.path.join(ROOT, "notebooks", L["notebook"]), "w").write(K.notebook(L, spec.NOTEBOOK))
print("built", L["slug"], "and", L["notebook"])
