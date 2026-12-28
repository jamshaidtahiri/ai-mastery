"""Lesson kit: builds a lesson page, its cheat sheet and its notebook from one spec module.

Usage:  python3 tools/build.py 02        (see tools/README part in the main README)
A spec lives in tools/lessons/lNN.py and defines LESSON (dict), CHEAT (dict), NOTEBOOK (list of cells).
"""
import html, json, re

SITE = "https://jamshaidtahiri.github.io/ai-mastery/"
REPO = "jamshaidtahiri/ai-mastery"
VER = "27"   # asset cache version; bump with sed across *.html when site.css/site.js/lesson.* change

LOGO = '''<svg viewBox="0 0 28 28" aria-hidden="true"><rect width="28" height="28" rx="8" fill="var(--ink)"/><path d="M6.5 20.5h15" stroke="var(--bg)" stroke-width="2.2" stroke-linecap="round"/><path d="M19 17.6l2.9 2.9-2.9 2.9" fill="none" stroke="var(--bg)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/><path d="M6.5 20.5h9" stroke="var(--hot)" stroke-width="3.4" stroke-linecap="round"/><path d="M6.5 20.5 15.5 7.5" stroke="var(--hot)" stroke-width="2.2" stroke-linecap="round"/><path d="M15.5 8.5v11" stroke="var(--bg)" stroke-width="1.2" stroke-dasharray="1.6 1.6" opacity=".7"/></svg>'''
MENU = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 6h14M3 10h14M3 14h14" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>'


def lab_link(P, nb):
    # nb=None: a lesson whose notebook needs PyTorch, which the in-browser lab cannot run; link to the lab's file list
    return f"{P}lab/notebooks/index.html?path={nb}" if nb else f"{P}lab/tree/index.html"


def colab(nb):
    return f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{nb}"


def topbar(P, current, nb):
    links = [("Home", P), ("Lessons", P + "#stages"), ("Concept map", P + "concept-map/"), ("Glossary", P + "glossary/"),
             ("Sources", P + "sources/"), ("Notebook lab", lab_link(P, nb))]
    cur = ' aria-current="page"'
    a = "".join(f'<a href="{h}"{cur if n == current else ""}>{n}</a>' for n, h in links)
    return (f'<a class="skip" href="#main">Skip to content</a>\n<nav class="am-top" aria-label="Course"><a class="am-brand" href="{P}">{LOGO}'
            f'<span class="am-name"><span class="am-long">From the dot product to </span><b>Agentic AI</b></span></a>'
            f'<button class="am-menu" type="button" aria-expanded="false" aria-controls="am-links">{MENU}Menu</button>'
            f'<div class="am-links" id="am-links">{a}</div><i class="am-read" aria-hidden="true"></i></nav>')


def footer(P, text, nb):
    nav = (f'<a href="{P}">Home</a><a href="{P}concept-map/">Concept map</a><a href="{P}glossary/">Glossary</a>'
           f'<a href="{P}sources/">Sources</a><a href="{lab_link(P, nb)}">Notebook lab</a><a href="https://github.com/{REPO}">GitHub</a>')
    return f'<footer class="am-foot"><div class="am-wrap"><span>{text}</span><nav aria-label="Footer">{nav}</nav></div></footer>'


def head(P, title, extra_css="", lesson_css=True):
    return (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n'
            f'<title>{title} · From the dot product to Agentic AI</title>\n'
            f'<link rel="icon" href="{P}assets/icon.svg" type="image/svg+xml">\n'
            f'<link rel="manifest" href="{P}manifest.webmanifest">\n<link rel="apple-touch-icon" href="{P}assets/apple-touch-icon.png">\n'
            f'<meta name="theme-color" content="#070a12" media="(prefers-color-scheme: light)">\n'
            f'<meta name="theme-color" content="#070a12" media="(prefers-color-scheme: dark)">\n'
            f'<link rel="preload" href="{P}assets/fonts/inter-latin.woff2" as="font" type="font/woff2" crossorigin>\n'
            f'<link rel="stylesheet" href="{P}assets/site.css?v={VER}">\n'
            + (f'<link rel="stylesheet" href="{P}assets/lesson.css?v={VER}">\n' if lesson_css else '')
            + f'<script>document.documentElement.classList.add("js");try{{var t=localStorage.getItem("am.theme");if(t)document.documentElement.dataset.theme=t;if(localStorage.getItem("am.side")==="off")document.documentElement.classList.add("side-off")}}catch(e){{}}</script>\n<script defer src="{P}assets/site.js?v={VER}"></script>\n'
            + (f'<style>\n{extra_css}\n</style>\n' if extra_css else '') + '</head>\n')


def stepper_html(sid, title, intro, aria, viewbox="0 0 420 320"):
    """Markup for AM.stepper(sid, {...}). The SVG is drawn by the lesson's own draw(step, t)."""
    return (f'<div class="stepper" id="{sid}"><h3>{title}</h3><p>{intro}</p><div class="stp">'
            f'<svg class="fig2" viewBox="{viewbox}" role="img" aria-label="{aria}"></svg><div>'
            '<div class="stctl" role="group" aria-label="Step controls"><button data-st="back" aria-label="Previous step">Back</button>'
            '<button data-st="play" class="pri" aria-label="Play">Play</button><button data-st="next" aria-label="Next step">Next</button>'
            '<button data-st="reset" aria-label="Start again">Start again</button></div>'
            '<div class="stcount" aria-live="polite"></div><ol class="stlist"></ol><div class="eq steq"></div></div></div></div>')


def quizbox(name):
    return f'<div class="quiz" data-quiz="{name}"></div>'


def fold(kicker, title, body, h="h2"):
    return f'<details class="gf"><summary><span class="gf-k">{kicker}</span><{h}>{title}</{h}></summary>{body}</details>'


def lesson_page(L):
    P = "../../"
    proj = L.get("kind") == "project"
    paper = L.get("kind") == "paper" or proj
    who = f'Stage {L["stage"]} project' if proj else "Paper walk-through" if paper else f'Lesson {L["num"]}'
    unit = "project" if proj else "walk-through" if paper else "lesson"
    nb = L["notebook"]
    secs = L["sections"]
    n_num = [s for s in secs if s.get("num", True)]
    # number sections in order
    k = 0
    for s in secs:
        if s.get("num", True):
            k += 1
            s["n"] = k
    route = "".join(
        f'<li data-secs="{" ".join(ids)}"><span class="rt-n">{i}</span><div><a href="#{ids[0]}">{t}</a><small>{sm}</small><span class="rt-c"></span></div></li>'
        for i, (t, sm, ids) in enumerate(L["route"], 1))
    toc = "".join(f'<li><a href="#{s["id"]}">{(str(s["n"]) + " ") if s.get("n") and s.get("num", True) else ""}{s["toc"]}</a></li>' for s in secs if not s.get("fold"))
    toc += ('' if proj else '<li><a href="#quiz">Quiz</a></li>') + '<li><a href="#code">Notebook</a></li>'
    body = []
    band = 0
    for s in secs:
        cls = "band plane" if band % 2 == 0 else "band"
        band += 1
        h2 = f'{s["n"]} · {s["h2"]}' if s.get("n") and s.get("num", True) else s["h2"]
        inner = s["body"]
        if s.get("fold"):
            body.append(f'<section class="{cls}" id="{s["id"]}">\n <div class="wrap">{fold("Go further · optional", h2, inner)}</div>\n</section>')
        else:
            body.append(f'<section class="{cls}" id="{s["id"]}">\n <div class="wrap">\n  <h2>{h2}</h2>\n{inner}\n </div>\n</section>')
    qcls = "band plane" if band % 2 == 0 else "band"
    ccls = "band" if qcls == "band plane" else "band plane"
    if proj:
        qcls, ccls = ccls, qcls
    nfinal = len(L["quiz"]["final"]) if not proj else 0
    words = {8: "Eight", 9: "Nine", 10: "Ten", 7: "Seven", 6: "Six", 12: "Twelve"}.get(nfinal, str(nfinal))
    quiz = (f'<section class="{qcls}" id="quiz">\n <div class="wrap">\n  <h2>{"Paper quiz" if paper else "Lesson quiz"}</h2>\n'
            f'  <p>{words} questions across the whole {unit}. Pick an answer: a right one says why it is right, a wrong one shows where the thinking slipped. Your score stays in this browser only.</p>\n'
            f'  {quizbox("final")}\n </div>\n</section>') if not proj else ''
    pipl = L.get("pip", "jupyterlab numpy matplotlib ipywidgets")
    code = (f'<section class="{ccls}" id="code">\n <div class="wrap">\n  <h2>Code it in the notebook</h2>\n  <p>{L["nb_intro"]}</p>\n'
            + (f'  <p class="nbacts"><a class="am-btn pri" href="{lab_link(P, nb)}">Run it in your browser</a><a class="am-btn" href="{colab(nb)}">Open in Colab</a></p>\n'
               if L.get("browser", True) else
               f'  <p class="nbacts"><a class="am-btn pri" href="{colab(nb)}">Open in Colab</a><a class="am-btn" href="https://raw.githubusercontent.com/{REPO}/main/notebooks/{nb}" download>Download the notebook</a></p>\n')
            + f'  <p class="small">{L.get("nb_note", "The browser version needs nothing installed; the first start downloads Python, so give it a minute." if L.get("browser", True) else "This notebook needs PyTorch, so it runs in Colab or on your own computer, not in the in-browser lab.")} The file is <a href="https://github.com/{REPO}/blob/main/notebooks/{nb}"><code>{nb}</code></a>.</p>\n'
            + fold("Optional", "Run it on your own computer, or fully offline",
                   f'<p>On your own machine, connected:</p><div class="copyrow"><span class="small">Connected machine</span><button data-c="c1">Copy</button></div>'
                   f'<pre><code id="c1">pip install {pipl}\njupyter lab {nb}</code></pre>'
                   f'<p>On an air-gapped machine, download the packages once where you have internet, carry the folder across, and install with no network:</p>'
                   f'<div class="copyrow"><span class="small">Connected machine</span><button data-c="c2">Copy</button></div><pre><code id="c2">pip download {pipl} -d wheels</code></pre>'
                   f'<div class="copyrow"><span class="small">Offline machine (same OS and Python version)</span><button data-c="c3">Copy</button></div>'
                   f'<pre><code id="c3">pip install --no-index --find-links wheels {pipl}\njupyter lab {nb}</code></pre>', h="h3")
            + '\n </div>\n</section>')
    kt = " · ".join(f'<a href="{P}glossary/#{i}">{t}</a>' for i, t in L["keyterms"])
    prev = L.get("prev")
    nxt = L.get("next")
    pager = []
    if not paper:
        pager.append(f'<a href="cheatsheet/"><small>Revise</small><b>Lesson {L["num"]} cheat sheet</b><span>Everything on one printable page.</span></a>')
    if prev:
        pager.append(f'<a href="{prev[2]}"><small>Before this</small><b>{prev[0]}</b><span>{prev[1]}</span></a>')
    if nxt and nxt[2]:
        pager.append(f'<a href="{nxt[2]}"><small>{"Next" if proj else "Back to the lesson" if paper else "Next lesson"}</small><b>{nxt[0]}</b><span>{nxt[1]}</span></a>')
    elif nxt:
        pager.append(f'<div aria-disabled="true"><small>Coming next</small><b>{nxt[0]}</b><span>{nxt[1]}</span></div>')
    nexts = (f'<section class="band lnext" id="next">\n <div class="wrap">\n  <h2>What next</h2>\n  <p>{L["next_text"]} See where this {unit} leads on the <a href="{P}concept-map/#{L["concept"]}">concept map</a>.</p>\n'
             f'  <p class="small"><b>{"Uses" if proj else "The paper itself" if paper else "Read beside this lesson"}:</b> {L["read"]}</p>\n'
             f'  <p class="small" id="keyterms"><b>Words from this {unit}:</b> {kt}</p>\n  <div class="am-pager">\n   ' + "\n   ".join(pager) + '\n  </div>\n </div>\n</section>')
    crumbs = (f'<ol class="am-crumbs" aria-label="You are here"><li><a href="{P}">Home</a></li><li><a href="{P}#stage-{L["stage"]}">Stage {L["stage"]} · {L["stage_name"]}</a></li>'
              f'<li aria-current="page">{who}</li></ol>')
    first = secs[0]["id"]
    header = (f'<header class="band lhead">\n <div class="wrap">\n  <div class="lh-main">\n  {crumbs}\n  <h1>{L["title"]}</h1>\n  <p class="lede">{L["lede"]}</p>\n'
              + (f'  <p class="lmeta">{who} · about {L["minutes"]} minutes · {L["needs"]}</p>\n' if proj else f'  <p class="lmeta">Stage {L["stage"]} · {who} · about {L["minutes"]} minutes · {L["needs"]}</p>\n')
              + f'  <div class="acts"><a class="am-btn pri" id="am-resume" href="#{first}">{"Start the project" if proj else "Start reading" if paper else "Start the lesson"}</a><a class="am-btn" id="am-restart" hidden href="#{first}">Start from the beginning</a></div>\n'
              f'  <p class="also">Also here: ' + ('' if paper else '<a href="cheatsheet/">one-page cheat sheet</a> · ') + f'<a href="{colab(nb)}">notebook</a>' + ('' if proj else ' · <a href="#quiz">jump to the quiz</a>') + '</p>\n  </div>\n'
              f'  <aside class="am-route" aria-labelledby="rt-h"><div class="rt-top"><h2 id="rt-h">Your route</h2><span class="am-pill" id="am-route-count">{len(n_num)} sections</span></div><ol>\n{route}\n</ol></aside>\n </div>\n</header>')
    quizjs = json.dumps(L["quiz"], ensure_ascii=False)
    tl = f'Stage {L["stage"]} project' if proj else "Paper" if paper else "Lesson " + str(L["num"])
    page = (head(P, f'{tl} · {L["short"]}', L.get("css", ""))
            + f'<body data-lesson="{L["slug"]}" data-title="{tl} · {html.escape(L["short"])}">\n'
            + topbar(P, "Lessons", nb if L.get("browser", True) else None) + '\n\n<main id="main">\n' + header + '\n'
            + (f'<section class="band rv-band" aria-label="Warm-up">\n <div class="wrap"><details class="gf rv"><summary><span class="gf-k">Warm-up · optional</span>'
               f'<h2><span class="rv-n">3</span> questions from earlier lessons</h2></summary>'
               f'<p class="small">Old questions come back here, the ones you missed first. Answers stay in this browser.</p>'
               f'<div class="quiz" data-quiz="review-live" id="am-review" data-num="{L["num"]}" data-stage="{L["stage"]}" data-src="{P}assets/review.json"></div></details></div>\n</section>\n'
               if not paper and L["num"] > 1 else '')
            + f'<nav class="am-toc" aria-label="Sections in this lesson"><ol>{toc}</ol></nav>\n\n'
            + "\n".join(body) + "\n" + quiz + "\n" + code + "\n" + nexts + "\n</main>\n"
            + footer(P, f'From the dot product to Agentic AI · Stage {L["stage"]}, ' + ('project' if proj else 'paper walk-through' if paper else f'Lesson {L["num"]}'), nb if L.get("browser", True) else None)
            + f'\n<script src="{P}assets/lesson.js?v={VER}"></script>\n<script>\nAM.quiz({quizjs});\nAM.review(document.getElementById("am-review"));\n</script>\n'
            + "".join(f'<script>\n{{\n{js}\n}}\n</script>\n' for js in L.get("js", []))
            + '</body>\n</html>\n')
    return page


CHEAT_CSS = None  # filled from Lesson 1's cheat sheet at build time


def cheat_page(L, C, css):
    P = "../../../"
    nb = L["notebook"]
    kf = "".join(
        (f'<div class="op">{p[0]}</div>' if p[0] else '') + f'<div class="p p{i}"><span class="m">{p[1]}</span><span class="l"><b>{p[2]}</b>{p[3]}</span></div>'
        for i, p in enumerate(C["key"], 1))
    boxes = "\n".join(f'<section class="box{" wide" if b.get("wide") else ""}"><h2>{b["h"]}</h2>{b["body"]}</section>' for b in C["boxes"])
    return (head(P, f'Lesson {L["num"]} cheat sheet · {L["short"]}', css, lesson_css=False)
            + f'<body>\n' + topbar(P, "Lessons", nb if L.get("browser", True) else None).replace('<i class="am-read" aria-hidden="true"></i>', '') + '\n'
            + f'<main class="wrap" id="main">\n<ol class="am-crumbs" aria-label="You are here"><li><a href="{P}">Home</a></li><li><a href="{P}#stage-{L["stage"]}">Stage {L["stage"]}</a></li><li><a href="../">Lesson {L["num"]}</a></li><li aria-current="page">Cheat sheet</li></ol>\n'
            + f'<h1>Lesson {L["num"]} cheat sheet</h1>\n<p class="lede">{C["lede"]}</p>\n'
            + f'<div class="top"><button class="btn p" onclick="window.print()">Print or save as PDF</button><a class="btn" href="../">Open the full lesson</a><a class="btn" href="{colab(nb)}">Notebook in Colab</a><a class="btn" href="{P}glossary/">Glossary</a></div>\n'
            + f'<section class="keyf" aria-label="The one formula to remember">\n <p class="kf-k">The one line to remember</p>\n <div class="kf-eq" role="img" aria-label="{C["key_aria"]}">{kf}</div>\n</section>\n'
            + f'<div class="grid">\n{boxes}\n</div>\n</main>\n'
            + footer(P, f'Lesson {L["num"]} cheat sheet · From the dot product to Agentic AI', nb if L.get("browser", True) else None) + '\n</body>\n</html>\n')


# ---------------- notebooks ----------------
SETUP = '''import sys
if sys.platform == "emscripten":          # JupyterLite: Python compiled to WebAssembly
    import piplite
    await piplite.install(["ipywidgets"])

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
print("NumPy", np.__version__, "| ipywidgets", widgets.__version__)'''

QUIZ_CELL = '''# Run this cell, then click an answer under each question.
QUIZ = {quiz}

try:
    import html, ipywidgets as widgets
    from IPython.display import display
    def show_quiz():
        boxes = []
        for i, (q, opts, right, why, hints) in enumerate(QUIZ):
            out = widgets.HTML()
            btns = [widgets.Button(description="ABCD"[j], layout=widgets.Layout(width="44px")) for j in range(len(opts))]
            for j, b in enumerate(btns):
                def on(b, i=i, j=j, out=out):
                    q, opts, right, why, hints = QUIZ[i]
                    out.value = ("<b style='color:#17703a'>Right.</b> " + html.escape(why)) if j == right else ("<b style='color:#a8191f'>Not quite.</b> " + html.escape(hints[j] or "") + " Try another.")
                b.on_click(on)
            rows = [widgets.HBox([b, widgets.HTML(html.escape(o), layout=widgets.Layout(width="auto"))]) for b, o in zip(btns, opts)]   # the whole option, wrapped
            boxes.append(widgets.VBox([widgets.HTML(f"<b>{{i + 1}}. {{html.escape(q)}}</b>"), widgets.VBox(rows), out]))
        display(widgets.VBox(boxes))
    show_quiz()
except ImportError:
    for i, (q, opts, right, why, hints) in enumerate(QUIZ, 1):
        print(f"{{i}}. {{q}}")
        for j, o in enumerate(opts):
            print("   ", "ABCD"[j] + ".", o)
    print("\\nAnswers:", ", ".join("ABCD"[q[2]] for q in QUIZ))'''


def notebook(L, cells):
    nb = L["notebook"]
    proj = L.get("kind") == "project"
    paper = L.get("kind") == "paper"
    top = ((f'# Stage {L["stage"]} project: {L["short"]}\n\n' if proj else f'# Paper walk-through: {L["short"]} (Stage {L["stage"]})\n\n' if paper else f'# Lesson {L["num"]}: {L["short"]} (Stage {L["stage"]})\n\n')
           + f'[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab(nb)})\n\n'
           + (f'**Project page:** [{L["short"]}]({SITE}projects/{L["slug"]}/) on the course site,' if proj else f'**Walk-through page:** [{L["short"]}]({SITE}papers/{L["slug"]}/) on the course site,' if paper else f'**Lesson page:** [{L["short"]}]({SITE}lessons/{L["slug"]}/) on the course site,') + f' From the dot product to Agentic AI. '
           f'The [concept map]({SITE}concept-map/) shows where this lesson leads.\n\n{L["nb_top"]}')
    setup_md = ('## 0. Setup\n\nColab and a local Jupyter already have what this notebook needs. In JupyterLite (Python running inside the browser) '
                'the next cell installs the widget package first; elsewhere it does nothing.')
    allc = [("md", top), ("md", L.get("nb_setup_md", setup_md)), ("code", L.get("nb_setup", SETUP))] + cells
    quiz = [[q[0], q[1], q[2], q[3], q[4]] for q in L["quiz"]["final"]]
    qtxt = "[\n" + ",\n".join("    " + repr(_plain(q)) for q in quiz) + ",\n]"
    if not proj: allc += [("md", "## Quiz\n\nThe same questions as the lesson page. A wrong answer tells you where the thinking slipped. In a plain Python console without widgets, the questions print with the answers at the bottom."),
             ("code", QUIZ_CELL.format(quiz=qtxt))]
    out = {"cells": [], "metadata": {"colab": {"name": nb, "provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (t, src) in enumerate(allc):
        lines = src.split("\n")
        lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        c = {"cell_type": "markdown" if t == "md" else "code", "id": f"c{i:02d}", "metadata": {}, "source": lines}
        if t != "md":
            c["execution_count"] = None
            c["outputs"] = []
        out["cells"].append(c)
    return json.dumps(out, ensure_ascii=False, indent=1) + "\n"


def _plain(q):
    """Quiz text for the notebook: strip HTML tags."""
    strip = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s)) if isinstance(s, str) else s
    return [strip(q[0]), [strip(o) for o in q[1]], q[2], strip(q[3]), [strip(h) if h else None for h in q[4]]]


def models_table(keys, intro=True):
    """The shared model table (tools/models.json): name, job, licence, size, date checked. One edit updates every lesson."""
    import os as _os
    M = json.load(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "models.json")))
    rows = "".join(f'<tr><td><b>{M[k]["name"]}</b><br><span class="small">{M[k]["job"]}</span></td><td>{M[k]["licence"]}</td>'
                   f'<td>{M[k]["facts"]}</td><td>{M[k]["file"]}</td><td>{M[k]["checked"]}</td></tr>' for k in keys)
    lead = ('<p class="small">The open models this stage names. Figures were read on each model\'s own page on the date shown; models change every few months, so check before you download. '
            'None of them was run on the course machine.</p>' if intro else '')
    return (lead + '<div class="scroll-x"><table class="wtab"><thead><tr><th>model</th><th>licence</th><th>facts</th><th>file size</th><th>checked</th></tr></thead><tbody>'
            + rows + '</tbody></table></div>')


def your_turn(n, title, task, stub, check, answer):
    """Cells for one 'Your turn' exercise in a notebook: the task, a cell to complete, a check that explains
    what went wrong in plain words, and a folded answer. No marks and no score.
    `check` should print a line that starts with 'Right' or 'Not yet'."""
    return [
        ("md", f"### Your turn {n}: {title}\n\n{task}\n\nFill in the lines marked `...`, run the cell, then run the check below it."),
        ("code", stub),
        ("code", "# Check (run after the cell above)\n" + check),
        ("md", "<details><summary>Show one answer</summary>\n\n```python\n" + answer + "\n```\n\nIf yours differs but the check says Right, it is right too.\n</details>"),
    ]


def add_your_turns(notebook, path):
    """Insert the 'Your turn' exercises listed in `path` (a file defining YT = [(after, title, task, stub, check, answer), ...],
    where `after` is the index in `notebook` of the cell each exercise follows) and number them in page order."""
    import os, re
    if not os.path.exists(path): return notebook
    env = {}; exec(open(path).read(), env)
    nb = list(notebook)
    for n, item in sorted(enumerate(sorted(env["YT"], key=lambda t: t[0])), key=lambda x: (-x[1][0], -x[0])):
        after, title, task, stub, check, answer = item
        check = re.sub(r"except \([^)]*\):", "except (TypeError, ValueError, AttributeError, IndexError, KeyError, ZeroDivisionError, RuntimeError):", check)
        nb[after + 1:after + 1] = your_turn(n + 1, title, task, _guard(stub), check, answer)
    return nb


def _guard(stub):
    """Wrap the demo lines at the end of a stub (after its last blank line) so the unfinished cell prints a hint instead of an error."""
    lines = stub.rstrip("\n").split("\n")
    if "" not in lines: return stub
    k = len(lines) - 1 - lines[::-1].index("")
    tail = lines[k + 1:]
    if not tail or any(l.startswith((" ", "\t", "def ", "class ", "try:", "@")) for l in tail): return stub
    return "\n".join(lines[:k + 1] + ["try:"] + ["    " + l for l in tail] +
                     ["except (TypeError, ValueError, IndexError, AttributeError):", "    print(\"Fill in the ... above, then run this cell again.\")"])


def project_steps(steps, first=1):
    """Notebook cells for a stage project: each step is (title, task, stub, check, answer), laid out like a
    'Your turn' exercise with a plain-words check and a folded answer. No marks and no score."""
    import re
    cells = []
    for n, (title, task, stub, check, answer) in enumerate(steps, first):
        check = re.sub(r"except \([^)]*\):", "except (TypeError, ValueError, AttributeError, IndexError, KeyError, ZeroDivisionError, RuntimeError, NameError, OSError, AssertionError):", check)
        if n > first:
            check = check.replace('print("Not yet: run the cell above first', 'print("Not yet: finish the steps before this one and run the cell above')
        stub = _guard(stub).replace("except (TypeError, ValueError, IndexError, AttributeError):\n    print(\"Fill in the ... above, then run this cell again.\")",
                                    "except (TypeError, ValueError, IndexError, AttributeError, KeyError, ZeroDivisionError, RuntimeError, NameError, AssertionError):\n    print(\"Fill in the ... above (and finish the steps before this one), then run this cell again.\")")
        c = your_turn(n, title, task, stub, check, answer)
        c[0] = ("md", c[0][1].replace(f"### Your turn {n}:", f"## Step {n}:", 1))
        cells += c
    return cells
