"""Update the shared pages from tools/plan.py STATUS: home stage cards and facts row, concept-map nodes, ring and caption,
the "Notebook lab" default stays Lesson 1. Also rewrites the lesson plan Markdown if a path is given:
  python3 tools/site_update.py [/mnt/project-files/ai-learning/lesson-plan.md]
A topic counts as having a lesson only when every lesson that covers it is live.
Only one session at a time should run this (it rewrites index.html and concept-map/index.html).
"""
import glob, html, json, math, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from plan import LESSONS, STATUS, STAGE_NAMES

KEEP_CASE = {"Bayesian", "Markov", "PyTorch", "A*", "Monte", "Carlo", "PDDL", "ROS", "PX4", "LoRA", "Self-RAG", "CRAG", "GraphRAG", "ColBERTv2", "DDPM", "PCA", "MCP", "RAG", "LLM", "LLMs", "Kalman"}
def lc(title):
    """Title in running text: lower-case each word except names and acronyms."""
    words = title.split(":")[0].split(" ")
    return " ".join(w if (w in KEEP_CASE or w[:1].isdigit() or (len(w) > 1 and w[1:2].isupper())) else w[:1].lower() + w[1:] for w in words)

live = [l for l in LESSONS if STATUS.get(l[0]) == "live"]
upcoming = next((l for l in LESSONS if STATUS.get(l[0]) != "live"), None)
cover = {}
for l in LESSONS:
    for t in l[4]:
        cover.setdefault(t, []).append(l)
done = {t for t, ls in cover.items() if all(STATUS.get(l[0]) == "live" for l in ls)}
nexts = set(t for t in (upcoming[4] if upcoming else []) if t not in done)

# ---------- concept map
cm_path = os.path.join(ROOT, "concept-map", "index.html"); cm = open(cm_path).read()
a = cm.index("const N=[") + len("const N=["); b = cm.index("];", a)
rows = re.findall(r'\[("[^"]+"),(\d+),("(?:[^"\\]|\\.)*"),("(?:[^"\\]|\\.)*")(?:,[^\]]*)?\]', cm[a:b])
out = []
num_words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
for tid, st, lab, desc in rows:
    t = json.loads(tid); d = json.loads(desc)
    d = re.sub(r"\s*(Covered in Lessons? [\d, and]+\.|Lessons? \d+[^.]*\.)$", "", d)
    if t in done:
        ns = [l[0] for l in cover[t]]
        d += f" Covered in Lesson{'s' if len(ns) > 1 else ''} {' and '.join(map(str, ns))}."
        out.append(f'[{tid},{st},{lab},{json.dumps(d, ensure_ascii=False)},"done","../lessons/{cover[t][0][1]}/"]')
    elif t in nexts:
        d += f" Lesson {upcoming[0]}, coming next."
        out.append(f'[{tid},{st},{lab},{json.dumps(d, ensure_ascii=False)},"next"]')
    else:
        out.append(f'[{tid},{st},{lab},{json.dumps(d, ensure_ascii=False)}]')
cm = cm[:a] + "\n" + ",\n".join(out) + "\n" + cm[b:]
# ring: 2° gap per stage, arcs sized by topics, radius 88 round (110, 110), starting at the top
tot = len(rows); per = [sum(1 for r in rows if int(r[1]) == s) for s in range(1, 14)]
k = (360 - 13 * 2) / tot
pt = lambda deg: (110 + 88 * math.cos(math.radians(deg)), 110 + 88 * math.sin(math.radians(deg)))
arc = lambda d0, d1: "M%.1f %.1fA88 88 0 %d 1 %.1f %.1f" % (*pt(d0), 1 if d1 - d0 > 180 else 0, *pt(d1))
old_titles = re.findall(r'<title>Stage (\d+) · (.*?): \d+ of \d+ topics with a lesson</title>', cm)
short = {int(n): name for n, name in old_titles}
ang = -90 + 1; paths = []; labels = []
cur_stage = upcoming[3] if upcoming else 13
for s in range(1, 14):
    span = per[s - 1] * k; dn = sum(1 for r in rows if int(r[1]) == s and json.loads(r[0]) in done)
    paths.append(f'<path class="sg {"cur" if s == cur_stage else ""}" d="{arc(ang, ang + span)}"><title>Stage {s} · {short.get(s, STAGE_NAMES[s-1])}: {dn} of {per[s-1]} topics with a lesson</title></path>')
    if dn:
        paths.append(f'<path class="dn" d="{arc(ang, ang + dn * k)}"/>')
    mid = math.radians(ang + span / 2)
    labels.append('<text class="sn" x="%.1f" y="%.1f" text-anchor="middle">%d</text>' % (110 + 103 * math.cos(mid), 114 + 103 * math.sin(mid), s))
    ang += span + 2
ndone = len(done)
cm = re.sub(r'(<figure class="ring"><svg [^>]*aria-label=")Course progress: \d+ of \d+', rf'\g<1>Course progress: {ndone} of {tot}', cm)
i = cm.index('<path class="sg'); j = cm.index('<text class="big"', i)
cm = cm[:i] + "".join(paths) + "".join(labels) + cm[j:]
cm = re.sub(r'<text class="big"([^>]*)>\d+ of \d+</text>', rf'<text class="big"\1>{ndone} of {tot}</text>', cm)
nl = len(live)
cap = (f'Each arc is a stage, sized by its topics. So far {nl} lesson{"s cover" if nl != 1 else " covers"} {ndone} topics'
       + (f'; <a href="../lessons/{live[-1][1]}/">Lesson {live[-1][0]}</a> is the newest' if live else "")
       + (f', and Lesson {upcoming[0]}, {html.escape(lc(upcoming[2]))}, comes next.' if upcoming else "."))
cm = re.sub(r"<figcaption>Each arc is a stage.*?</figcaption>", f"<figcaption>{cap}</figcaption>", cm, flags=re.S)
open(cm_path, "w").write(cm)

# ---------- home
hp = os.path.join(ROOT, "index.html"); h = open(hp).read()
blurb = {l[0]: l for l in LESSONS}
desc_path = os.path.join(HERE, "home_blurbs.json")
blurbs = json.load(open(desc_path)) if os.path.exists(desc_path) else {}
for s in range(1, 14):
    i = h.index(f'<article class="stage') if False else h.index(f'id="stage-{s}"')
    i = h.rfind("<article", 0, i); j = h.index("</article>", i) + len("</article>")
    art = h[i:j]
    ls = [l for l in live if l[3] == s]
    ntop = per[s - 1]; nd = sum(1 for r in rows if int(r[1]) == s and json.loads(r[0]) in done)
    active = bool(ls) or (upcoming and upcoming[3] == s)
    if nd == ntop:
        meta = f'<span class="am-pill">Lessons ready</span> {nd} of {ntop} topics have a lesson'
    elif ls:
        meta = f'<span class="am-pill hot">In progress</span> {nd} of {ntop} topics have a lesson'
    else:
        meta = f"{ntop} topics · lessons to come"
    art = re.sub(r'<article class="stage[^"]*"', f'<article class="stage{" active" if active else ""}"', art, count=1)
    art = re.sub(r'<p class="meta">.*?</p>', f'<p class="meta">{meta}</p>', art, count=1, flags=re.S)
    lis = "".join(f'<li><a href="lessons/{l[1]}/"><b>Lesson {l[0]:02d}:</b> {html.escape(l[2])}</a> <a class="cs" href="lessons/{l[1]}/cheatsheet/">cheat sheet</a>'
                  f'<span>{blurbs.get(str(l[0]), "")}</span></li>' for l in ls)
    pj = glob.glob(os.path.join(ROOT, "projects", f"stage-{s}-*", "index.html"))
    if pj and lis:
        pslug = os.path.basename(os.path.dirname(pj[0]))
        pt = re.search(r"<h1[^>]*>(.*?)</h1>", open(pj[0]).read(), re.S).group(1)
        lis += f'<li class="proj"><a href="projects/{pslug}/"><b>Stage project:</b> {pt}</a><span>Optional, no marks: an hour or two that puts the stage to work.</span></li>'
    elif s == 13 and lis:
        lis += '<li class="proj"><a href="lessons/87-agentrag/#project"><b>Stage project:</b> build agentRAG yourself, in Lesson 87</a><span>This stage is itself the project: Lesson 87 joins every part and gives the six steps.</span></li>'
    art = re.sub(r'\n <details class="ls".*?</details>', "", art, flags=re.S)
    art = re.sub(r'\n <ul class="lessons">.*?</ul>', "", art, flags=re.S)
    if lis:
        # D5: lesson lists fold to one line; stage 1 is open for a new learner, and
        # assets/site.js opens the stage of the lesson the learner last read instead
        art = art.replace("</header>", f'</header>\n <details class="ls" id="ls-{s}"{" open" if s == 1 else ""}><summary>{len(ls)} lesson{"s" if len(ls) != 1 else ""}</summary><ul class="lessons">{lis}</ul><p class="am-savep" hidden><button type="button" class="am-save" data-stage="{s}">Save this stage for offline</button> <span class="am-saved" aria-live="polite"></span></p></details>', 1)
    def chip(m):
        t = m.group(2)
        cls = "done" if t in done else "next" if t in nexts else ""
        return f'<a class="chip {cls}" href="concept-map/#{t}">'
    art = re.sub(r'<a class="chip ([a-z]*)" href="concept-map/#([a-z]+)">', chip, art)
    h = h[:i] + art + h[j:]
# D7: the facts row under the home heading was dropped, so nothing else to update here
open(hp, "w").write(h)

if len(sys.argv) > 1:
    md = subprocess.check_output([sys.executable, os.path.join(HERE, "plan_md.py")]).decode()
    open(sys.argv[1], "w").write(md)
print(f"site: {nl} lessons live, {ndone} of {tot} topics done; next: {upcoming[0] if upcoming else 'none'}")
import subprocess as _sp
for _t in ("review_bank.py", "pwa_head.py", "site_index.py"):
    _sp.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), _t)], check=True)
