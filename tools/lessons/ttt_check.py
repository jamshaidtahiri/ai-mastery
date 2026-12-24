import math, random
L=[(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
def win(b):
    for a,c,d in L:
        if b[a]!='.' and b[a]==b[c]==b[d]: return b[a]
    return None
def moves(b): return [i for i in range(9) if b[i]=='.']
cnt=[0]
def minimax(b,p):
    cnt[0]+=1
    w=win(b)
    if w: return 1 if w=='X' else -1
    m=moves(b)
    if not m: return 0
    vals=[minimax(b[:i]+p+b[i+1:],'O' if p=='X' else 'X') for i in m]
    return max(vals) if p=='X' else min(vals)
def ab(b,p,a=-2,be=2):
    cnt[0]+=1
    w=win(b)
    if w: return 1 if w=='X' else -1
    m=moves(b)
    if not m: return 0
    if p=='X':
        v=-2
        for i in m:
            v=max(v,ab(b[:i]+p+b[i+1:],'O',a,be));a=max(a,v)
            if a>=be:break
        return v
    v=2
    for i in m:
        v=min(v,ab(b[:i]+p+b[i+1:],'X',a,be));be=min(be,v)
        if a>=be:break
    return v
cnt[0]=0;v=minimax('.'*9,'X');print('minimax value',v,'nodes',cnt[0])
cnt[0]=0;v=ab('.'*9,'X');print('alphabeta value',v,'nodes',cnt[0])
# reachable positions
seen=set();st=['.'*9]
while st:
    b=st.pop()
    if b in seen:continue
    seen.add(b)
    if win(b):continue
    p='X' if b.count('X')==b.count('O') else 'O'
    for i in moves(b): st.append(b[:i]+p+b[i+1:])
print('positions',len(seen))
# small tree
T=[[5,9,2],[7,8,6],[1,10,4]]
print([min(x) for x in T],max(min(x) for x in T))
# UCB
N=14
for w,n in [(6,10),(3,4)]: print(w/n+math.sqrt(2)*math.sqrt(math.log(N)/n))
