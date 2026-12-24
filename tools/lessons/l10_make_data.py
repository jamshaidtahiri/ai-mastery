import numpy as np, json, sys
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
def make(seed=1,n=200):
    rng=np.random.default_rng(seed)
    wind=np.round(rng.uniform(0,40,n),0); temp=np.round(rng.uniform(-5,40,n),0)
    good=((wind<22)&(temp>2)&(temp<34)).astype(int)
    flip=rng.random(n)<0.12; y=np.where(flip,1-good,good)
    return wind,temp,y
def leaves(m):
    tr=m.tree_;out=[]
    def rec(n,box):
        if tr.children_left[n]==-1:
            v=tr.value[n][0];out.append([round(float(b),2) for b in box]+[int(np.argmax(v))]);return
        f,th=tr.feature[n],tr.threshold[n]
        b1=list(box);b2=list(box)
        if f==0: b1[1]=min(b1[1],th); b2[0]=max(b2[0],th)
        else: b1[3]=min(b1[3],th); b2[2]=max(b2[2],th)
        rec(tr.children_left[n],b1);rec(tr.children_right[n],b2)
    rec(0,[0,40,-5,40]);return out
w,t,y=make();X=np.c_[w,t];tr=np.arange(120);va=np.arange(120,200)
res={'wind':w.tolist(),'temp':t.tolist(),'y':y.tolist(),'ntr':120,'depth':{}}
for d in range(1,11):
    m=DecisionTreeClassifier(max_depth=d,criterion='entropy',random_state=0).fit(X[tr],y[tr])
    res['depth'][d]={'tr':round(m.score(X[tr],y[tr]),3),'va':round(m.score(X[va],y[va]),3),'leaves':leaves(m)}
    print(d,res['depth'][d]['tr'],res['depth'][d]['va'],len(res['depth'][d]['leaves']))
full=DecisionTreeClassifier(criterion='entropy',random_state=0).fit(X[tr],y[tr]);print('full',full.get_depth(),full.get_n_leaves(),full.score(X[tr],y[tr]),full.score(X[va],y[va]))
rf=RandomForestClassifier(200,criterion='entropy',random_state=0).fit(X[tr],y[tr]);print('rf',rf.score(X[va],y[va]),rf.feature_importances_)
gb=GradientBoostingClassifier(random_state=0,max_depth=2,n_estimators=100).fit(X[tr],y[tr]);print('gb',gb.score(X[va],y[va]))
m1=DecisionTreeClassifier(max_depth=1,criterion='entropy',random_state=0).fit(X[tr],y[tr]);t_=m1.tree_
print('root feature',t_.feature[0],'thr',t_.threshold[0],'counts',t_.value[:3],'n',t_.n_node_samples[:3],'imp',t_.impurity[:3])
print('class balance train',y[tr].sum(),len(tr))
json.dump(res,open('/home/user/build/l10.json','w'))
