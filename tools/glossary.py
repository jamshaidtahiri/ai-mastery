"""Glossary: terms live in tools/glossary.json; this script rewrites the term list and the A–Z bar of glossary/index.html.
Add a lesson's terms in its spec as TERMS = [dict(id, name, also, def, phys, first=(href from the glossary page, label), rel=[ids])].
  python3 tools/glossary.py            merge every lessons/lNN.py TERMS into glossary.json, then rewrite the page
  python3 tools/glossary.py --extract  (one time) read the terms already on the page into glossary.json
Only one session at a time should run this, because it rewrites one shared page.
"""
import html, importlib, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
PAGE = os.path.join(ROOT, "glossary", "index.html"); DATA = os.path.join(HERE, "glossary.json")
s = open(PAGE).read()
i = s.index('<div class="list" id="list">'); j = s.index('</div>\n<p class="empty"', i)

if "--extract" in sys.argv:
    terms = []
    for m in re.finditer(r'<article class="term" id="([^"]+)".*?</article>', s[i:j], re.S):
        a = m.group(0)
        g = lambda pat: (re.search(pat, a, re.S).group(1) if re.search(pat, a, re.S) else "")
        first = re.search(r'<p class="meta">First seen in <a href="([^"]+)">(.*?)</a>', a)
        terms.append(dict(id=m.group(1), name=html.unescape(g(r'<h2><a [^>]*>(.*?)</a></h2>')),
                          also=html.unescape(g(r'<p class="also">Also called: (.*?)</p>')),
                          defn=html.unescape(g(r'</p>\s*<p>(.*?)</p>\s*<p class="phys">') or g(r'</h2>\s*<p>(.*?)</p>')),
                          phys=html.unescape(g(r'<p class="phys"><b>What it means in the real world:</b> (.*?)</p>')),
                          first=[first.group(1), html.unescape(first.group(2))] if first else None,
                          rel=re.findall(r'<a class="chip" href="#([^"]+)">', a)))
    json.dump(terms, open(DATA, "w"), ensure_ascii=False, indent=1)
    print("extracted", len(terms)); sys.exit()

terms = {t["id"]: t for t in json.load(open(DATA))}
for f in sorted(os.listdir(os.path.join(HERE, "lessons"))):
    if re.match(r"[lp]\d\d\.py$", f):
        mod = importlib.import_module("lessons." + f[:-3])
        for t in getattr(mod, "TERMS", []):
            t = dict(t); t["first"] = list(t["first"]) if t.get("first") else None
            old = terms.get(t["id"])
            if old and old.get("first") and old["first"][0].startswith("../lessons/01"):
                t["first"] = old["first"]          # keep the earliest lesson as "first seen"
            terms[t["id"]] = {**(old or {}), **t}
missing = {r for t in terms.values() for r in t.get("rel", []) if r not in terms}
assert not missing, f"related terms without an entry: {missing}"
items = sorted(terms.values(), key=lambda t: t["name"].lower())
e = lambda x: html.escape(x, quote=False)
name = {t["id"]: t["name"] for t in items}
arts = []
for t in items:
    text = " ".join([t["name"], t.get("also", ""), t.get("defn", ""), t.get("phys", "")]).lower()
    first = f'\n <p class="meta">First seen in <a href="{t["first"][0]}">{e(t["first"][1])}</a></p>' if t.get("first") else ""
    rel = f'\n <div class="rel">' + " ".join(f'<a class="chip" href="#{r}">{e(name[r])}</a>' for r in t["rel"]) + '</div>' if t.get("rel") else ""
    also = f'\n <p class="also">Also called: {e(t["also"])}</p>' if t.get("also") else ""
    arts.append(f'<article class="term" id="{t["id"]}" data-text="{html.escape(text)}">\n <h2><a href="#{t["id"]}">{e(t["name"])}</a></h2>{also}\n <p>{e(t["defn"])}</p>\n'
                f' <p class="phys"><b>What it means in the real world:</b> {e(t["phys"])}</p>{first}{rel}\n</article>')
s = s[:i] + '<div class="list" id="list">\n' + "\n".join(arts) + "\n" + s[j:]
letters = sorted({t["name"][0].upper() for t in items})
s = re.sub(r'<nav class="az" aria-label="Jump to letter">.*?</nav>', '<nav class="az" aria-label="Jump to letter">' + "".join(f'<a href="#L-{l}">{l}</a>' for l in letters) + '</nav>', s, count=1)
open(PAGE, "w").write(s)
json.dump(sorted(terms.values(), key=lambda t: t["id"]), open(DATA, "w"), ensure_ascii=False, indent=1)
print("glossary:", len(items), "terms")
