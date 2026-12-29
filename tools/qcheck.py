import sys,importlib; sys.path.insert(0,'/home/claude/am2/tools')
from collections import Counter
for n in sys.argv[1:]:
    m=importlib.import_module(f'lessons.{n}')
    q=getattr(m,'QUIZ',{})
    bad={k:[i for i,x in enumerate(qs) if len(x[1][x[2]])>max(len(o) for j,o in enumerate(x[1]) if j!=x[2])] for k,qs in q.items()}
    ok = not bad.get('q1') and not bad.get('q2') and len(bad.get('final',[]))<=3
    print(n, 'OK' if ok else 'FIX', bad, {k:dict(Counter(x[2] for x in qs)) for k,qs in q.items()}, {k:all(len(x[1])==len(x[4])==4 for x in qs) for k,qs in q.items()})
