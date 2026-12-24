import numpy as np, json
rng=np.random.default_rng(3)
# three ways a pump runs: idle, normal, overloaded  (vibration mm/s, temperature C)
C=[(1.5,30),(4.0,45),(6.5,62)];S=[(0.5,3),(0.6,3.5),(0.7,4)];N=[20,25,15]
pts=np.vstack([np.c_[rng.normal(c[0],s[0],n),rng.normal(c[1],s[1],n)] for c,s,n in zip(C,S,N)])
pts=np.round(pts,1);rng.shuffle(pts)
def fp_init(X,k):
    idx=[0]
    for _ in range(k-1):
        d=np.min(((X[:,None,:]-X[idx][None])**2).sum(-1),axis=1);idx.append(int(np.argmax(d)))
    return X[idx].copy()
def kmeans(X,k,scale):
    Z=X/scale;c=fp_init(Z,k);hist=[c.copy()]
    for it in range(100):
        lab=np.argmin(((Z[:,None,:]-c[None])**2).sum(-1),axis=1)
        nc=np.array([Z[lab==j].mean(0) for j in range(k)])
        if np.allclose(nc,c):break
        c=nc;hist.append(c.copy())
    inertia=((Z-c[lab])**2).sum()
    return lab,c*scale,inertia,it
if __name__=="__main__":
    scale=np.array([1.0,10.0])   # vibration in mm/s, temperature in tens of degrees: similar spreads
    for k in range(1,7):
        lab,c,inn,it=kmeans(pts,k,scale);print(k,round(inn,2),it,np.round(c,2).tolist())
    json.dump({'pts':pts.tolist()},open('/home/user/build/l11.json','w'))
