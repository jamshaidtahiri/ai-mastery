import heapq, itertools, random
from collections import deque
DIRS=[(-1,0),(0,1),(1,0),(0,-1)]  # up right down left (row, col)
def parse(rows):
    g=[list(r) for r in rows]; S=G=None
    for r,row in enumerate(g):
        for c,ch in enumerate(row):
            if ch=='S':S=(r,c)
            if ch=='G':G=(r,c)
    return g,S,G
def nbrs(g,u):
    R,C=len(g),len(g[0])
    for dr,dc in DIRS:
        r,c=u[0]+dr,u[1]+dc
        if 0<=r<R and 0<=c<C and g[r][c]!='#': yield (r,c)
cost=lambda g,v: 5 if g[v[0]][v[1]]=='~' else 1
def run(g,S,G,alg,w=1.0):
    cnt=itertools.count();par={};exp=0
    h=lambda v: abs(v[0]-G[0])+abs(v[1]-G[1])
    if alg=='bfs':
        par={S:None};q=deque([S])
        while q:
            u=q.popleft();exp+=1
            if u==G:break
            for v in nbrs(g,u):
                if v not in par:par[v]=u;q.append(v)
    elif alg=='dfs':
        par={S:None};st=[S];done=set()
        while st:
            u=st.pop()
            if u in done:continue
            done.add(u);exp+=1
            if u==G:break
            for v in reversed(list(nbrs(g,u))):
                if v not in done:par[v]=u;st.append(v)
    else:
        f=lambda d,v: d+(0 if alg=='ucs' else (w*h(v) if alg=='astar' else 0)) if alg!='greedy' else h(v)
        pq=[(f(0,S),next(cnt),0,S,None)];done={}
        while pq:
            _,_,d,u,p=heapq.heappop(pq)
            if u in done:continue
            done[u]=p;exp+=1
            if u==G:break
            for v in nbrs(g,u):
                if v not in done:
                    nd=d+cost(g,v);heapq.heappush(pq,(f(nd,v),next(cnt),nd,v,u))
        par=done
    if G not in par: return dict(exp=exp,steps=None,cost=None)
    p=[G]
    while par[p[0]] is not None: p.insert(0,par[p[0]])
    return dict(exp=exp,steps=len(p)-1,cost=sum(cost(g,v) for v in p[1:]),path=p)
ROWS=["............",
      "...#........",
      ".S.#...~~...",
      "...#...~~.G.",
      "...#...~~...",
      ".......~~...",
      "...####~~...",
      "............"]
if __name__=="__main__":
    g,S,G=parse(ROWS)
    for a in ['bfs','dfs','ucs','greedy','astar']:
        r=run(g,S,G,a);print(a,r['exp'],r['steps'],r['cost'])
