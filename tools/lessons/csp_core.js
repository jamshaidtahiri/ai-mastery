function cspNb(V,E){const nb={};V.forEach(v=>nb[v]=new Set());E.forEach(([a,b])=>{nb[a].add(b);nb[b].add(a)});return nb}
function cspSolve(V,E,dom,method,asg0){const nb=cspNb(V,E),st={nodes:0,back:0};
 function rec(asg,doms){if(Object.keys(asg).length===V.length)return Object.assign({},asg);
  const un=V.filter(v=>!(v in asg));let v=un[0];
  if(method==='mrv')v=un.reduce((b,x)=>doms[x].length<doms[b].length?x:b,un[0]);
  for(const val of doms[v]){st.nodes++;
   if(method==='bt'&&[...nb[v]].some(n=>asg[n]===val))continue;
   asg[v]=val;let nd=doms;
   if(method!=='bt'){nd={};V.forEach(x=>{nd[x]=(x in asg)?doms[x].slice():doms[x].filter(y=>!(nb[v].has(x)&&y===val))});nd[v]=[val];
    if(V.some(x=>!(x in asg)&&nd[x].length===0)){delete asg[v];st.back++;continue}}
   const r=rec(asg,nd);if(r)return r;delete asg[v];st.back++}
  return null}
 const doms={};V.forEach(v=>doms[v]=(asg0&&v in asg0)?[asg0[v]]:dom.slice());
 const asg=Object.assign({},asg0||{});
 if(method!=='bt'){for(const v in asg)for(const n of nb[v])if(!(n in asg))doms[n]=doms[n].filter(y=>y!==asg[v])}
 const r=rec(asg,doms);return{sol:r,nodes:st.nodes,back:st.back}}
function cspAC3(V,E,doms){const nb=cspNb(V,E),D={};V.forEach(v=>D[v]=doms[v].slice());const q=[];V.forEach(x=>nb[x].forEach(y=>q.push([x,y])));
 while(q.length){const[x,y]=q.shift();if(D[y].length===1&&D[x].includes(D[y][0])){D[x]=D[x].filter(v=>v!==D[y][0]);if(!D[x].length)return{D,dead:x};nb[x].forEach(z=>{if(z!==y)q.push([z,x])})}}
 return{D,dead:null}}
