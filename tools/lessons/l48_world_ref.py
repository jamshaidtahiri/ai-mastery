import numpy as np, heapq, math, time
W,H=20.0,20.0
# obstacles: rectangles (x0,y0,x1,y1) and circles (cx,cy,r)
RECTS=[(4,0,5,13),(9,7,10,20),(14,0,15,9.75),(14,10.25,15,17.3),(14,18.7,15,20)]
CIRCLES=[(7,16,1.2),(12,3.5,1.2),(17.5,5,1.0)]
START,GOAL=(1.0,1.0),(19.0,19.0)
def free(x,y,rad=0.0):
    if x<rad or y<rad or x>W-rad or y>H-rad: return False
    for (a,b,c,d) in RECTS:
        dx=max(a-x,0,x-c); dy=max(b-y,0,y-d)
        if dx*dx+dy*dy<=rad*rad: return False
    for (cx,cy,r) in CIRCLES:
        if (x-cx)**2+(y-cy)**2<=(r+rad)**2: return False
    return True
def seg_free(p,q,rad,step=0.05):
    L=math.dist(p,q); k=max(2,int(L/step)+1)
    return all(free(p[0]+(q[0]-p[0])*i/(k-1),p[1]+(q[1]-p[1])*i/(k-1),rad) for i in range(k))
def astar_grid(res,rad):
    nx,ny=int(W/res),int(H/res)
    occ=np.array([[not free((i+0.5)*res,(j+0.5)*res,rad) for j in range(ny)] for i in range(nx)])
    s=(int(START[0]/res),int(START[1]/res)); g=(int(GOAL[0]/res),int(GOAL[1]/res))
    if occ[s] or occ[g]: return None
    D=[(1,0,1),(-1,0,1),(0,1,1),(0,-1,1),(1,1,math.sqrt(2)),(1,-1,math.sqrt(2)),(-1,1,math.sqrt(2)),(-1,-1,math.sqrt(2))]
    h=lambda a: math.dist(a,g)
    openq=[(h(s),0.0,s)]; best={s:0.0}; parent={s:None}; exp=0
    while openq:
        f,c,u=heapq.heappop(openq)
        if c>best[u]+1e-12: continue
        exp+=1
        if u==g: break
        for dx,dy,w in D:
            v=(u[0]+dx,u[1]+dy)
            if not(0<=v[0]<nx and 0<=v[1]<ny) or occ[v]: continue
            if dx and dy and (occ[u[0]+dx,u[1]] or occ[u[0],u[1]+dy]): continue
            nc=c+w
            if nc<best.get(v,1e18): best[v]=nc; parent[v]=u; heapq.heappush(openq,(nc+h(v),nc,v))
    if g not in parent: return dict(found=False,expanded=exp,cells=nx*ny)
    path=[]; u=g
    while u: path.append(((u[0]+0.5)*res,(u[1]+0.5)*res)); u=parent[u]
    path=path[::-1]; path[0]=START; path[-1]=GOAL
    return dict(found=True,path=path,length=sum(math.dist(path[i],path[i+1]) for i in range(len(path)-1)),expanded=exp,cells=nx*ny)
def rrt(rad,seed,step=1.0,goal_bias=0.1,maxit=20000):
    rng=np.random.default_rng(seed); nodes=[START]; par=[-1]
    for it in range(maxit):
        q=GOAL if rng.random()<goal_bias else (rng.random()*W,rng.random()*H)
        i=min(range(len(nodes)),key=lambda k:(nodes[k][0]-q[0])**2+(nodes[k][1]-q[1])**2)
        p=nodes[i]; d=math.dist(p,q)
        if d<1e-9: continue
        new=q if d<=step else (p[0]+(q[0]-p[0])*step/d,p[1]+(q[1]-p[1])*step/d)
        if not seg_free(p,new,rad): continue
        nodes.append(new); par.append(i)
        if math.dist(new,GOAL)<=step and seg_free(new,GOAL,rad):
            nodes.append(GOAL); par.append(len(nodes)-2)
            path=[]; k=len(nodes)-1
            while k!=-1: path.append(nodes[k]); k=par[k]
            path=path[::-1]
            return dict(found=True,path=path,length=sum(math.dist(path[i],path[i+1]) for i in range(len(path)-1)),nodes=len(nodes),iters=it+1)
    return dict(found=False,nodes=len(nodes),iters=maxit)
def shortcut(path,rad,seed,tries=200):
    rng=np.random.default_rng(seed); p=list(path)
    for _ in range(tries):
        if len(p)<3: break
        i,j=sorted(rng.choice(len(p),2,replace=False))
        if j-i<2: continue
        if seg_free(p[i],p[j],rad): p=p[:i+1]+p[j:]
    return p
def plen(p): return sum(math.dist(p[i],p[i+1]) for i in range(len(p)-1))
def fly_time(path,vmax=3.0,amax=2.0):
    # stop at every corner sharper than 10 degrees; trapezoid per straight run
    runs=[]; cur=0.0
    for i in range(len(path)-1):
        cur+=math.dist(path[i],path[i+1])
        if i+2<len(path):
            a=np.subtract(path[i+1],path[i]); b=np.subtract(path[i+2],path[i+1])
            ang=math.degrees(math.acos(max(-1,min(1,np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)))))
            if ang>10: runs.append(cur); cur=0.0
    runs.append(cur); t=0.0
    for L in runs:
        da=vmax*vmax/amax
        t+= 2*vmax/amax+(L-da)/vmax if L>=da else 2*math.sqrt(L/amax)
    return t,len(runs)
