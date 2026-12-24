import numpy as np
DT = 0.25
ACC = [-2.0, 0.0, 2.0]          # let it sink faster, hold speed, brake/climb (m/s^2 relative to hover)
class Landing:
    """1-D drone descent: state (height m, vertical speed m/s, up is positive). Land softly: |speed| <= 1 m/s at touchdown."""
    def __init__(self, seed=0, gust=0.1): self.rng=np.random.default_rng(seed); self.gust=gust
    def reset(self):
        self.h=self.rng.uniform(10,20); self.v=self.rng.uniform(-2,0); self.t=0; return np.array([self.h,self.v])
    def step(self,a):
        self.v+=ACC[a]*DT+self.rng.normal(0,self.gust); self.h+=self.v*DT; self.t+=1
        if self.h<=0:
            soft = abs(self.v)<=1.0
            return np.array([0.0,self.v]), (10.0 if soft else -10.0), True, soft
        if self.t>=200 or self.h>40: return np.array([self.h,self.v]), -20.0, True, False
        return np.array([self.h,self.v]), -0.1, False, False
def evaluate(policy, n=1000, seed=123):
    env=Landing(seed); soft=0; steps=[]; G=[]
    for _ in range(n):
        s=env.reset(); done=False; ret=0
        while not done:
            s,r,done,ok=env.step(policy(s)); ret+=r
        soft+=ok; steps.append(env.t); G.append(ret)
    return soft/n, float(np.mean(steps)), float(np.mean(G))
rnd=np.random.default_rng(0)
def random_policy(s): return int(rnd.integers(3))
def rule(s, target=-0.6):
    h,v=s
    # stopping distance at 2 m/s^2 from speed v: v^2/4; brake when close
    if h < v*v/4 + 1.0 and v < target: return 2
    return 0 if v > -4 else 1
if __name__=="__main__":
    print("random", evaluate(random_policy))
    print("rule", evaluate(rule))
    print("always hold", evaluate(lambda s:1))
def rule2(s):
    h,v=s
    vt=-min(3.0, max(0.5, 0.6*np.sqrt(2*2.0*max(h,0))))
    if v < vt-0.25: return 2
    if v > vt+0.25: return 0
    return 1
if __name__=="__main__":
    print("rule2", evaluate(rule2))
