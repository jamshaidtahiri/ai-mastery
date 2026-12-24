import importlib,sys,re,html,json
sys.path.insert(0,'/home/claude/am2/tools')
DRIVE={2:("1TvRG9yrBtUQT6yCXfhYXyq-kAa8FG6zV","1Smh6AzmswPiXMJzsweGhzNw5TR58-S-p"),
3:("1XdjHc_cQdhDO4M8_k-yAXx-UVqru8dIp","1NGcUqg0QjRhvyp7tCT9BcXYVRfdwJwEu"),
4:("1Dk_lFqv6CZPTcFaYN4DzciYJwNMZkdZc","1xHjUWYJzHNvPL6J9rBSARgzSoSGZM13Z"),
5:("1jhQgnp0xYlCC7kJMmZxKhAoPeOh1xBKy","13aKNoF748-gbADvBW2ccUJiGMHDgdH78"),
6:("1XuFxyk4IvWRnz5G-WB5oEmm9VOCGyLHw","1CUBRi6XWFkGYcppp4Ow9DVUIdqbrxy_R")}
SITE="https://jamshaidtahiri.github.io/ai-mastery/"
def inline(s):
    s=re.sub(r'<a [^>]*>(.*?)</a>',r'\1',s,flags=re.S)
    s=re.sub(r'</?b>','**',s)
    s=re.sub(r'</?(i|em)>','*',s)
    s=re.sub(r'<code>(.*?)</code>',r'`\1`',s)
    s=re.sub(r'<br\s*/?>',' ',s)
    s=re.sub(r'<[^>]+>','',s)
    return html.unescape(s).strip()
def block(h):
    out=[]
    m=re.search(r'<pre><code>(.*?)</code></pre>',h,re.S)
    if m:
        return "```python\n"+html.unescape(m.group(1))+"\n```"
    for row in re.findall(r'<tr>(.*?)</tr>',h,re.S):
        cells=[inline(c) for c in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>',row,re.S)]
        out.append("- **"+cells[0]+":** "+" · ".join(cells[1:]))
    for li in re.findall(r'<li>(.*?)</li>',h,re.S):
        out.append("- "+inline(li))
    if not out:
        for p in re.findall(r'<p>(.*?)</p>',h,re.S): out.append(inline(p))
    return "\n".join(out)
res={}
for n in range(2,7):
    m=importlib.import_module(f'lessons.l0{n}'); L=m.LESSON; C=m.CHEAT
    slug=L['slug']; nb=f"lesson-{slug}.ipynb"
    url=SITE+f"lessons/{slug}/"
    folder,fid=DRIVE[n]
    secs=" · ".join(inline(s['toc']) if s.get('toc') else s['id'] for s in L['sections'])
    md=[f"✅ **Status: live Dec 24 2026.** Stage 1 · Lesson {n} · about {L['minutes']} minutes · {inline(L["needs"])}.",
        "", inline(L['lede']), "",
        "## Permanent copies (outside Claude)", "",
        f"- **Lesson page:** [{L['short']}]({url}) on the course website",
        f"- **Cheat sheet:** [Lesson {n} on one page]({url}cheatsheet/) (printable)",
        f"- **Quiz:** [lesson quiz]({url}#quiz), plus quick checks inside the lesson; every wrong answer explains the mistake",
        f"- **Glossary:** [course glossary]({SITE}glossary/), Lesson {n} adds {len(m.TERMS)} terms",
        f"- **Notebook in the browser (nothing to install):** [JupyterLite lab]({SITE}lab/notebooks/index.html?path={nb})",
        f"- **Open in Colab:** [{nb}](https://colab.research.google.com/github/jamshaidtahiri/ai-mastery/blob/main/notebooks/{nb})",
        f"- **Notebook in the repo:** [notebooks/{nb}](https://github.com/jamshaidtahiri/ai-mastery/blob/main/notebooks/{nb})",
        f"- **Notebook in Drive:** [{nb}](https://colab.research.google.com/drive/{fid})",
        f"- Folder: [Lesson {n:02d} - {L['short']}](https://drive.google.com/drive/folders/{folder})",
        f"- **Read beside it:** {inline(L['read'])}",
        "", "## Sections on the page", "", secs, ""]
    for b in C['boxes']:
        md += [f"## {b['h']}", "", block(b['body']), ""]
    md += ["## Words from this lesson", "", " · ".join(k[1] for k in L['keyterms']), ""]
    nt=inline(L.get('next_text','')) if L.get('next_text') else ''
    md += ["## Next", "", nt or "See the course home.", ""]
    res[n]={"title":f"Lesson {n}: {L['title']} (Stage 1)","md":"\n".join(md)}
json.dump(res,open('/home/user/build/notion.json','w'),ensure_ascii=False,indent=1)
print(res[4]['md'])
