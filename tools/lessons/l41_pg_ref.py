import numpy as np, torch, torch.nn as nn, time, json, sys
torch.set_num_threads(2)
DT=0.25
class VecLanding:
    """N drones at once. Action: acceleration in m/s^2, clipped to [-2, 2]. Same rewards as Lesson 40's task."""
    def __init__(self, n, seed=0, gust=0.1): self.n=n; self.rng=np.random.default_rng(seed); self.gust=gust; self.h=np.zeros(n); self.v=np.zeros(n); self.t=np.zeros(n,int); self.reset_all()
    def reset_idx(self, idx):
        self.h[idx]=self.rng.uniform(10,20,len(idx)); self.v[idx]=self.rng.uniform(-2,0,len(idx)); self.t[idx]=0
    def reset_all(self): self.reset_idx(np.arange(self.n))
    def obs(self): return np.stack([self.h/20, self.v/4],1).astype(np.float32)
    def step(self, a):
        a=np.clip(a,-2,2); self.v+=a*DT+self.rng.normal(0,self.gust,self.n); self.h+=self.v*DT; self.t+=1
        r=np.full(self.n,-0.1); done=np.zeros(self.n,bool); soft=np.zeros(self.n,bool)
        land=self.h<=0; soft=land&(np.abs(self.v)<=1); r[land]=np.where(soft[land],10.0,-10.0); done|=land
        out=(~land)&((self.t>=200)|(self.h>40)); r[out]=-20.0; done|=out
        fin=np.nonzero(done)[0]; info=(soft.copy(), done.copy())
        if len(fin): self.reset_idx(fin)
        return self.obs(), r, done, info
class Policy(nn.Module):
    def __init__(s):
        super().__init__(); s.mu=nn.Sequential(nn.Linear(2,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1)); s.logstd=nn.Parameter(torch.tensor([0.0]))
        s.v=nn.Sequential(nn.Linear(2,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
    def dist(s,o): return torch.distributions.Normal(s.mu(o).squeeze(-1), s.logstd.exp())
def evaluate(pol, n=1000, seed=123, greedy=True):
    env=VecLanding(n, seed); done_any=np.zeros(n,bool); soft=np.zeros(n,bool); steps=np.zeros(n)
    o=env.obs()
    for k in range(200):
        with torch.no_grad():
            d=pol.dist(torch.tensor(o)); a=(d.mean if greedy else d.sample()).numpy()
        o,r,done,(sf,dn)=env.step(a)
        new=dn&~done_any; soft[new]=sf[new]; steps[new]=k+1; done_any|=dn
        if done_any.all(): break
    steps[~done_any]=200
    return float(soft.mean()), float(steps.mean())
def train(alg, seed=0, iters=150, nenv=32, horizon=64, gamma=0.97, lam=0.95, lr=3e-4, epochs=4, clip=0.2):
    torch.manual_seed(seed); env=VecLanding(nenv, seed); pol=Policy(); opt=torch.optim.Adam(pol.parameters(), lr=lr)
    o=env.obs(); hist=[]
    for it in range(iters):
        O=[];A=[];Rw=[];D=[];LP=[];V=[]
        for t in range(horizon):
            ot=torch.tensor(o)
            with torch.no_grad(): d=pol.dist(ot); a=d.sample(); lp=d.log_prob(a); v=pol.v(ot).squeeze(-1)
            o2,r,done,_=env.step(a.numpy()); O.append(ot);A.append(a);Rw.append(torch.tensor(r,dtype=torch.float32));D.append(torch.tensor(done,dtype=torch.float32));LP.append(lp);V.append(v); o=o2
        with torch.no_grad(): vlast=pol.v(torch.tensor(o)).squeeze(-1)
        O=torch.stack(O);A=torch.stack(A);Rw=torch.stack(Rw);D=torch.stack(D);LP=torch.stack(LP);V=torch.stack(V)
        adv=torch.zeros_like(Rw); ret=torch.zeros_like(Rw)
        if alg in ("reinforce","plain"):
            g=vlast*0  # Monte-Carlo-like: returns to the end of the window, bootstrapped with nothing
            for t in reversed(range(horizon)): g=Rw[t]+gamma*g*(1-D[t]); ret[t]=g
            adv=ret-V if alg=="reinforce" else ret       # baseline: the critic (none for "plain")
        else:
            gae=torch.zeros(nenv); nv=vlast
            for t in reversed(range(horizon)):
                delta=Rw[t]+gamma*nv*(1-D[t])-V[t]; gae=delta+gamma*lam*(1-D[t])*gae; adv[t]=gae; nv=V[t]
            ret=adv+V
        Of=O.reshape(-1,2);Af=A.reshape(-1);LPf=LP.reshape(-1);advf=adv.reshape(-1);retf=ret.reshape(-1)
        advn=(advf-advf.mean())/(advf.std()+1e-8)
        for ep in range(epochs if alg=="ppo" else 1):
            for mb in torch.randperm(len(Af)).split(512):
                d=pol.dist(Of[mb]); lp=d.log_prob(Af[mb])
                if alg=="ppo":
                    ratio=(lp-LPf[mb]).exp(); pl=-torch.min(ratio*advn[mb], ratio.clamp(1-clip,1+clip)*advn[mb]).mean()
                else: pl=-(lp*advn[mb]).mean()
                vl=((pol.v(Of[mb]).squeeze(-1)-retf[mb])**2).mean()
                loss=pl+0.5*vl-0.0*d.entropy().mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(),0.5); opt.step()
        if (it+1)%25==0: hist.append((it+1, evaluate(pol, 300)))
    return pol, hist
if __name__=="__main__":
    for alg in ("reinforce","ppo"):
        for seed in range(2):
            t0=time.time(); pol,h=train(alg,seed); print(alg,seed,round(time.time()-t0),"s",h, "final", evaluate(pol), "std", round(float(pol.logstd.exp().detach()),3), flush=True)
