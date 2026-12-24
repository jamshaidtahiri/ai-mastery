"""Writes assets/review.json: every live lesson's final quiz, for the warm-up block at the top of each lesson (AM.review in lesson.js).
Run after building lessons: python3 tools/review_bank.py   (site_update.py runs it too)."""
import importlib, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from plan import LESSONS, STATUS
from answers import balance

def lesson1():
    s = open(os.path.join(ROOT, "lessons", "01-vectors", "index.html")).read()
    i = s.index('{', s.index('const Q ='))
    js = 'const Q=' + s[i:s.index('\n  };', i) + 4] + ';process.stdout.write(JSON.stringify(Q))'
    return json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout)

bank = {}
for n, slug, title, stage, *_ in LESSONS:
    if STATUS.get(n) != "live": continue
    if n == 1:
        fin = lesson1()["final"]; short = "Vectors and the dot product"
    else:
        spec = importlib.import_module(f"lessons.l{n:02d}")
        fin = balance(spec.LESSON["quiz"], seed=1000 + n)["final"]; short = spec.LESSON["short"]
    bank[n] = dict(slug=slug, short=short, stage=stage, qs=[[q[0], q[1], q[2], q[3], q[4] if len(q) > 4 else None] for q in fin])
open(os.path.join(ROOT, "assets", "review.json"), "w").write(json.dumps(bank, ensure_ascii=False, separators=(",", ":")))
print("review bank:", len(bank), "lessons,", sum(len(b["qs"]) for b in bank.values()), "questions")
