"""Write assets/course.json (stages, lessons, papers, stage projects: the course sidebar) and assets/search.json
(lessons, their sections, glossary words and pages: the keyboard search). Run by site_update.py."""
import glob, html, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from plan import LESSONS, STATUS, STAGE_NAMES

def text(s): return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()

papers = {}
for p in glob.glob(os.path.join(ROOT, "papers", "*", "index.html")):
    s = open(p).read(); slug = os.path.basename(os.path.dirname(p))
    m = re.search(r'Back to the lesson</small><b>Lesson (\d+)', s)
    t = re.search(r"<h1[^>]*>(.*?)</h1>", s, re.S)
    if m and t: papers.setdefault(int(m.group(1)), []).append({"title": text(t.group(1)), "url": f"papers/{slug}/", "slug": slug})

projects = {}
for p in glob.glob(os.path.join(ROOT, "projects", "*", "index.html")):
    s = open(p).read(); slug = os.path.basename(os.path.dirname(p))
    m = re.search(r'<p class="lmeta">Stage (\d+) · Stage \d+ project', s)
    t = re.search(r"<h1[^>]*>(.*?)</h1>", s, re.S)
    if m and t: projects[int(m.group(1))] = {"title": text(t.group(1)), "url": f"projects/{slug}/", "slug": slug}

course = {"stages": []}
for s_i, name in enumerate(STAGE_NAMES, 1):
    ls = []
    for n, slug, title, st, *_ in LESSONS:
        if st != s_i: continue
        live = STATUS.get(n) == "live" and os.path.exists(os.path.join(ROOT, "lessons", slug, "index.html"))
        ls.append({"n": n, "title": title, "slug": slug, "url": f"lessons/{slug}/" if live else None, "papers": papers.get(n, [])})
    course["stages"].append({"n": s_i, "name": name, "lessons": ls, "project": projects.get(s_i)})
json.dump(course, open(os.path.join(ROOT, "assets", "course.json"), "w"), ensure_ascii=False, separators=(",", ":"))

items = [{"k": "page", "t": t, "s": sub, "u": u} for t, sub, u in [
    ("Home", "All 13 stages and where to start", ""), ("Concept map", "How all the topics connect", "concept-map/"),
    ("Glossary", "Every word in the course", "glossary/"), ("Sources", "The books and papers to read beside each stage", "sources/")]]
for st in course["stages"]:
    for l in st["lessons"]:
        if not l["url"]: continue
        items.append({"k": "lesson", "t": f'Lesson {l["n"]} · {l["title"]}', "s": f'Stage {st["n"]} · {st["name"]}', "u": l["url"]})
        page = open(os.path.join(ROOT, l["url"], "index.html")).read()
        for sid, h in re.findall(r'<section class="band[^"]*" id="([a-z0-9-]+)">\s*<div class="wrap">\s*<h2>(.*?)</h2>', page, re.S):
            if sid in ("quiz", "code", "next"): continue
            items.append({"k": "section", "t": text(h).split(" · ", 1)[-1], "s": f'Lesson {l["n"]} · {l["title"]}', "u": f'{l["url"]}#{sid}'})
        items.append({"k": "cheat", "t": f'Cheat sheet · Lesson {l["n"]}', "s": l["title"], "u": l["url"] + "cheatsheet/"})
        for pp in l["papers"]:
            items.append({"k": "paper", "t": pp["title"], "s": f'Paper walk-through with Lesson {l["n"]}', "u": pp["url"]})
for st in course["stages"]:
    if st["project"]:
        items.append({"k": "project", "t": st["project"]["title"], "s": f'Stage {st["n"]} project · optional, no marks', "u": st["project"]["url"]})
g = open(os.path.join(ROOT, "glossary", "index.html")).read()
for tid, name, defn in re.findall(r'<article class="term" id="([^"]+)"[^>]*>\s*<h2><a[^>]*>(.*?)</a></h2>.*?<p>(.*?)</p>', g, re.S):
    d = text(defn); items.append({"k": "word", "t": text(name), "s": d[:110] + ("…" if len(d) > 110 else ""), "u": f"glossary/#{tid}"})
json.dump(items, open(os.path.join(ROOT, "assets", "search.json"), "w"), ensure_ascii=False, separators=(",", ":"))
print(f"site index: {sum(len(s['lessons']) for s in course['stages'])} lessons in the sidebar, {len(items)} search entries")
