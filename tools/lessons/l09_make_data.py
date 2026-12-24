import numpy as np, json, sys
def make(seed):
    rng=np.random.default_rng(seed)
    h=np.round(np.sort(rng.uniform(0,24,20)),1)
    T=np.round(15+6*np.sin(2*np.pi*(h-9)/24)+rng.normal(0,1.0,20),1)
    idx=np.arange(20); val=idx[1::3]; tr=np.setdiff1d(idx,val)
    return h,T,tr,val
def fits(h,T,tr,val):
    u=h/12-1
    out=[]
    for d in range(10):
        c=np.polyfit(u[tr],T[tr],d)
        out.append((d,np.mean((np.polyval(c,u[tr])-T[tr])**2),np.mean((np.polyval(c,u[val])-T[val])**2),c))
    return out
if __name__=="__main__":
    for seed in range(12):
        h,T,tr,val=make(seed);r=fits(h,T,tr,val)
        print(seed,[(d,round(a,2),round(b,2)) for d,a,b,_ in r])
