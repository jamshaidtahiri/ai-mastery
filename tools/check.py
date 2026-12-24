"""Checks every href and #anchor on every page, and that every inline script parses (needs node). Run: python3 tools/check.py"""
import re,os,html,subprocess,json
import os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
pages=[p for p in subprocess.check_output(['git','-c','safe.directory=*','-C',R,'ls-files','-co','--exclude-standard']).decode().split() if p.endswith('.html')]
ids={}
for p in pages:
    s=open(R+p).read()
    ids[p]=set(re.findall(r'\bid="([^"]+)"',s))|set(re.findall(r'\bname="([^"]+)"',s))
bad=[]
for p in pages:
    s=open(R+p).read()
    body=re.sub(r'<script.*?</script>','',s,flags=re.S)
    for h in re.findall(r'(?:href|src)="([^"]+)"',body):
        h=html.unescape(h)
        if h.startswith(('http','mailto:','data:','javascript:')) or '${' in h: continue
        if h.startswith('/ai-mastery/'): tgt=h[len('/ai-mastery/'):]; base=''
        else:
            base=os.path.dirname(p)
            tgt=h
        path,_,frag=tgt.partition('#')
        path=path.split('?')[0]
        if path.startswith('lab/') or '/lab/' in path or path.endswith('lab/notebooks/index.html'): continue
        full=os.path.normpath(os.path.join(base,path)) if path else p
        if os.path.isdir(R+full) or full.endswith('/') or path.endswith('/') : full=os.path.join(full,'index.html')
        full=os.path.normpath(full)
        if not os.path.exists(R+full): bad.append((p,h,'missing file')); continue
        if frag and full.endswith('.html'):
            if frag not in ids.get(full,set()) and not frag.startswith(('L-',)) and full!='concept-map/index.html':
                bad.append((p,h,'missing anchor'))
print('pages',len(pages)); print('\n'.join(map(str,bad)) or 'no broken links')
# js parse
for p in pages:
    s=open(R+p).read()
    for k,js in enumerate(re.findall(r'<script(?![^>]*src)[^>]*>(.*?)</script>',s,re.S)):
        open(os.path.join(os.environ.get('TMPDIR','/tmp'),'am-check.js'),'w').write(js)
        r=subprocess.run(['node','-e','new Function(require("fs").readFileSync(process.argv[1],"utf8"))',os.path.join(os.environ.get('TMPDIR','/tmp'),'am-check.js')],capture_output=True,text=True)
        if r.returncode: print('JS ERROR',p,k,r.stderr[:300])
# answer spread: right answers even over A to D, no letter three times running,
# and the right option never carries a wrong-answer reason (tools/answers.py)
import json as _json, ast as _ast, glob as _glob, sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answers import check as _spread, length_check as _length
def _l1_quiz(s):
    i = s.index('{', s.index('const Q ='))
    js = 'const Q=' + s[i:s.index('\n  };', i) + 4] + ';process.stdout.write(JSON.stringify(Q))'
    return _json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout)
for p in sorted(_glob.glob(R + 'lessons/*/index.html') + _glob.glob(R + 'papers/*/index.html') + _glob.glob(R + 'projects/*/index.html')):
    s = open(p).read()
    m = re.search(r'AM\.quiz\((\{.*?\})\);\n', s, re.S)
    Q = _json.loads(m.group(1)) if m else (_l1_quiz(s) if 'const Q =' in s else None)
    for prob in (_spread(Q) if Q else ['no quiz found']):
        print('ANSWER SPREAD', p[len(R):], prob)
    for prob in (_length(Q) if Q else []):
        print('LONGEST OPTION', p[len(R):], prob)
for p in sorted(_glob.glob(R + 'notebooks/*.ipynb')):
    for c in _json.load(open(p))['cells']:
        src = ''.join(c['source'])
        if 'QUIZ = [' not in src: continue
        vals = {n.targets[0].id: _ast.literal_eval(n.value) for n in _ast.parse(src).body
                if isinstance(n, _ast.Assign) and getattr(n.targets[0], 'id', '') in ('QUIZ', 'HINTS')}
        qs = [list(q) for q in vals['QUIZ']]
        if 'HINTS' in vals: qs = [q[:4] + [h] for q, h in zip(qs, vals['HINTS'])]
        for prob in _spread(qs):
            print('ANSWER SPREAD', p[len(R):], prob)
        for prob in _length(qs):
            print('LONGEST OPTION', p[len(R):], prob)
print('answer spread and option length checked')

# ---- CSS variables: every var(--x) used in a page must be defined in the shared CSS (an unknown one silently breaks the whole rule)
import glob as _g, re as _re, os as _os
_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_defined = set()
for _css in _g.glob(_os.path.join(_root, "assets", "*.css")):
    _defined |= set(_re.findall(r"(--[a-z0-9-]+)\s*:", open(_css).read()))
_bad = []
for _p in _g.glob(_os.path.join(_root, "**", "*.html"), recursive=True):
    if "/lab/" in _p:
        continue
    _txt = open(_p).read()
    _defined_here = _defined | set(_re.findall(r"(--[a-z0-9-]+)\s*:", _txt))
    for _v in sorted(set(_re.findall(r"var\((--[a-z0-9-]+)", _txt)) - _defined_here):
        _bad.append((_os.path.relpath(_p, _root), _v))
for _b in _bad:
    print("UNDEFINED CSS VARIABLE", _b)
print("css variables checked")

# ---- inline lab scripts: each runs in its own { } block, so a script that calls $('id') must define $ itself
for _p in pages:
    for _k, _js in enumerate(_re.findall(r'<script>(.*?)</script>', open(R + _p).read(), _re.S)):
        if "$(" in _js and not _re.search(r"[,\s;{(]\$\s*=\s*(id|\()|function \$\(|const \$\s*=", _js):
            print("SCRIPT USES $ WITHOUT DEFINING IT", _p, _k)
print("lab scripts checked")
