function plGround(P,K){const A=[];for(const a of P)for(const b of P)if(a!==b)A.push([`fly ${a} ${b}`,[`drone-at ${a}`],[`drone-at ${b}`],[`drone-at ${a}`]]);
 for(const p of K)for(const l of P){A.push([`pick ${p} ${l}`,[`drone-at ${l}`,`at ${p} ${l}`,'empty'],[`holding ${p}`],[`at ${p} ${l}`,'empty']]);A.push([`drop ${p} ${l}`,[`drone-at ${l}`,`holding ${p}`],[`at ${p} ${l}`,'empty'],[`holding ${p}`]])}return A}
const plKey=s=>[...s].sort().join('|');
function plApply(s,a){const t=new Set(s);a[3].forEach(f=>t.delete(f));a[2].forEach(f=>t.add(f));return t}
function plBFS(init,goal,A){const k0=plKey(init),par=new Map([[k0,null]]),q=[init];let i=0,exp=0;
 while(i<q.length){const s=q[i++];exp++;if(goal.every(f=>s.has(f))){const p=[];let k=plKey(s);while(par.get(k)){p.unshift(par.get(k)[1]);k=par.get(k)[0]}return{plan:p,exp}}
  for(const a of A)if(a[1].every(f=>s.has(f))){const t=plApply(s,a),k=plKey(t);if(!par.has(k)){par.set(k,[plKey(s),a[0]]);q.push(t)}}}
 return{plan:null,exp}}
