import importlib,sys,re,html,json
sys.path.insert(0,'/home/claude/am2/tools')
import os
COPIES=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'copies.json')))
DRIVE={int(k):(v['drive_folder'],v['drive_notebook']) for k,v in COPIES.items() if k.isdigit() and 'drive_folder' in v}
SITE="https://jamshaidtahiri.github.io/ai-mastery/"
def inline(s):
    s=re.sub(r'<a [^>]*>(.*?)</a>',r'\1',s,flags=re.S)
    s=re.sub(r'</?b>','**',s)
    s=re.sub(r'</?(i|em)>','*',s)
    s=re.sub(r'<code>(.*?)</code>',r'`\1`',s)
    s=re.sub(r'<br\s*/?>',' ',s)
    s=re.sub(r'<sup>(.*?)</sup>',r'^\1',s)
    s=re.sub(r'<sub>(.*?)</sub>',r'_\1',s)
    s=re.sub(r'<[^>]+>','',s)
    return html.unescape(s).strip()
def block(h):
    out=[]
    m=re.search(r'<pre><code>(.*?)</code></pre>',h,re.S)
    if m:
        return "```python\n"+html.unescape(m.group(1))+"\n```"
    for row in re.findall(r'<tr>(.*?)</tr>',h,re.S):
        cells=[inline(c) for c in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>',row,re.S)]
        rest=" · ".join(c for c in cells[1:] if c)
        out.append(("- **"+cells[0]+":** " if cells[0] else "- ")+rest)
    for li in re.findall(r'<li>(.*?)</li>',h,re.S):
        out.append("- "+inline(li))
    if not out:
        for p in re.findall(r'<p>(.*?)</p>',h,re.S): out.append(inline(p))
    return "\n".join(out)
res={}
lo,hi=(int(a) for a in sys.argv[1:3]) if len(sys.argv)>2 else (2,6)
for n in range(lo,hi+1):
    m=importlib.import_module(f'lessons.l{n:02d}'); L=m.LESSON; C=m.CHEAT
    slug=L['slug']; nb=f"lesson-{slug}.ipynb"
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)),'lessons',f'p{n:02d}.py')):
        P=importlib.import_module(f'lessons.p{n:02d}').LESSON; L=dict(L, paper=(P['short'],P['slug'],P.get('browser',True)))
        if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)),'lessons',f'p{n:02d}b.py')):
            P2=importlib.import_module(f'lessons.p{n:02d}b').LESSON; L['paper2']=(P2['short'],P2['slug'],P2.get('browser',True))
    url=SITE+f"lessons/{slug}/"
    folder,fid=DRIVE.get(n,(None,None))
    secs=" · ".join(inline(s['toc']) if s.get('toc') else s['id'] for s in L['sections'])
    md=[f"✅ **Status: live {os.environ.get("LIVE_DATE", "Dec 24 2026")}.** Stage {L["stage"]} · Lesson {n} · about {L['minutes']} minutes · {inline(L["needs"])}.",
        "", inline(L['lede']), "",
        "## Permanent copies (outside Claude)", "",
        f"- **Lesson page:** [{L['short']}]({url}) on the course website",
        f"- **Cheat sheet:** [Lesson {n} on one page]({url}cheatsheet/) (printable)",
        f"- **Quiz:** [lesson quiz]({url}#quiz), plus quick checks inside the lesson; every wrong answer explains the mistake",
        f"- **Glossary:** [course glossary]({SITE}glossary/), Lesson {n} adds {len(m.TERMS)} terms",
        (f"- **Notebook in the browser (nothing to install):** [JupyterLite lab]({SITE}lab/notebooks/index.html?path={nb})"
         if L.get("browser", True) else
         "- **Notebook:** needs PyTorch, so it runs in Colab or on your own computer (no internet needed once installed), not in the in-browser lab"),
        f"- **Open in Colab:** [{nb}](https://colab.research.google.com/github/jamshaidtahiri/ai-mastery/blob/main/notebooks/{nb})",
        f"- **Notebook in the repo:** [notebooks/{nb}](https://github.com/jamshaidtahiri/ai-mastery/blob/main/notebooks/{nb})",
        *([f"- **Notebook in Drive:** [{nb}](https://colab.research.google.com/drive/{fid})",
           f"- Folder: [Lesson {n:02d} - {L['short']}](https://drive.google.com/drive/folders/{folder})"] if fid else
          ["- **Notebook in Drive:** added once this stage's notebooks are final (the repo copy above is the current one)"]),
        *([f"- **Paper walk-through:** [{P_[0]}]({SITE}papers/{P_[1]}/), with its own notebook ({'runs in the browser lab' if P_[2] else 'needs PyTorch'})" for P_ in (L.get('paper'), L.get('paper2')) if P_]),
        f"- **Read beside it:** {inline(L['read'])}",
        "", "## Sections on the page", "", secs, ""]
    for b in C['boxes']:
        md += [f"## {b['h']}", "", block(b['body']), ""]
    md += ["## Words from this lesson", "", " · ".join(k[1] for k in L['keyterms']), ""]
    nt=inline(L.get('next_text','')) if L.get('next_text') else ''
    md += ["## Next", "", nt or "See the course home.", ""]
    res[n]={"title":f"Lesson {n}: {L['title']} (Stage {L["stage"]})","md":"\n".join(md)}
json.dump(res,open('/home/user/build/notion.json','w'),ensure_ascii=False,indent=1)
print(res[lo]['md'])
