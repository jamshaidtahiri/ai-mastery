import math, random
from ttt_check import win, moves
def other(p): return 'O' if p=='X' else 'X'
class Node:
    def __init__(s,b,p,parent=None,move=None):
        s.b,s.p,s.parent,s.move=b,p,parent,move;s.kids=[];s.untried=moves(b) if not win(b) else [];s.n=0;s.w=0.0
def mcts(b,p,iters,rng,c=math.sqrt(2)):
    root=Node(b,p)
    for _ in range(iters):
        node=root
        while not node.untried and node.kids:
            node=max(node.kids,key=lambda k:k.w/k.n+c*math.sqrt(math.log(node.n)/k.n))
        if node.untried:
            i=node.untried.pop(0)
            ch=Node(node.b[:i]+node.p+node.b[i+1:],other(node.p),node,i);node.kids.append(ch);node=ch
        bb,pp=node.b,node.p
        while not win(bb) and moves(bb):
            i=rng.choice(moves(bb));bb=bb[:i]+pp+bb[i+1:];pp=other(pp)
        wnr=win(bb)
        while node:
            node.n+=1
            mover=other(node.p)        # the player who made the move into this node
            node.w+= 1 if wnr==mover else 0.5 if wnr is None else 0
            node=node.parent
    return root
for b,p,it in [("XO..X.O..","X",200),("XO..X.O..","X",1000),("."*9,"X",3000),("X...O...X","O",1000)]:
    r=mcts(b,p,it,random.Random(0))
    print(b,p,it,sorted([(k.move,k.n,round(k.w/k.n,2)) for k in r.kids],key=lambda t:-t[1])[:5])
