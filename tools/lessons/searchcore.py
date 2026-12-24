"""Shared grid-search code for Lessons 14 and 15: the JS search core (checked against tools/lessons/grid_check.py on 300 random maps)
and the grid lab. Mud costs 5 to enter, a free cell 1, walls block. Ties: first in, first out."""
ROWS = [".......~~...",
        "...#...~~...",
        ".S.#...~~...",
        "...#...~~.G.",
        "...#...~~...",
        ".......~~...",
        "...####~~...",
        "............"]

CORE = r'''
const DIRS=[[-1,0],[0,1],[1,0],[0,-1]];
function gnb(g,u){const R=g.length,C=g[0].length,o=[];for(const[dr,dc]of DIRS){const r=u[0]+dr,c=u[1]+dc;if(r>=0&&r<R&&c>=0&&c<C&&g[r][c]!=='#')o.push([r,c])}return o}
const gcost=(g,v)=>g[v[0]][v[1]]==='~'?5:1,K=v=>v[0]+','+v[1];
function gsearch(g,S,G,alg,w){w=w||1;const par=new Map(),order=[];let exp=0;const h=v=>Math.abs(v[0]-G[0])+Math.abs(v[1]-G[1]);
 if(alg==='bfs'){par.set(K(S),null);const q=[S];let i=0;while(i<q.length){const u=q[i++];exp++;order.push(u);if(K(u)===K(G))break;for(const v of gnb(g,u))if(!par.has(K(v))){par.set(K(v),u);q.push(v)}}}
 else if(alg==='dfs'){par.set(K(S),null);const st=[S],done=new Set();while(st.length){const u=st.pop();if(done.has(K(u)))continue;done.add(K(u));exp++;order.push(u);if(K(u)===K(G))break;for(const v of gnb(g,u).reverse())if(!done.has(K(v))){par.set(K(v),u);st.push(v)}}}
 else{const f=(d,v)=>alg==='greedy'?h(v):alg==='astar'?d+w*h(v):d;let cnt=0;const pq=[[f(0,S),cnt++,0,S,null]],done=new Map();
  while(pq.length){let bi=0;for(let i=1;i<pq.length;i++){const a=pq[i],b=pq[bi];if(a[0]<b[0]||(a[0]===b[0]&&a[1]<b[1]))bi=i}
   const[,,d,u,p]=pq.splice(bi,1)[0];if(done.has(K(u)))continue;done.set(K(u),p);exp++;order.push(u);if(K(u)===K(G))break;
   for(const v of gnb(g,u))if(!done.has(K(v))){const nd=d+gcost(g,v);pq.push([f(nd,v),cnt++,nd,v,u])}}
  done.forEach((v,k)=>par.set(k,v))}
 if(!par.has(K(G)))return{exp,order,path:null,steps:null,cost:null};
 const path=[G];while(par.get(K(path[0])))path.unshift(par.get(K(path[0])));
 return{exp,order,path,steps:path.length-1,cost:path.slice(1).reduce((s,v)=>s+gcost(g,v),0)}}
'''


def lab_html(pid, aria, clear=False):
    return (f'<div class="lab2"><div><svg id="{pid}" class="fig2" viewBox="0 0 362 242" role="img" aria-label="{aria}"></svg>'
            f'<p class="small">Tap or click a cell to change it: free → wall → mud (costs 5) → free. S is the start, G the goal.</p></div>'
            f'<div><div class="btns" id="{pid}alg" role="group" aria-label="Search method"></div>'
            f'<div class="res" id="{pid}res" aria-live="polite"></div>'
            f'<div class="btns"><button id="{pid}reset">Reset the map</button>' + (f'<button id="{pid}clear">Open field: no walls or mud</button>' if clear else '') + '</div></div></div>')


def lab_js(pid, algs, default):
    """algs: list of (key, label). The lab redraws on every change."""
    import json
    return CORE + r'''
const P=''' + json.dumps(pid) + r''',ALG=''' + json.dumps(algs) + r''',ROWS0=''' + json.dumps(ROWS) + r''';
const $=id=>document.getElementById(id);let g=ROWS0.map(r=>r.split('')),alg=''' + json.dumps(default) + r''';
const find=ch=>{for(let r=0;r<g.length;r++)for(let c=0;c<g[0].length;c++)if(g[r][c]===ch)return[r,c]};
function draw(){
 $(P+'alg').innerHTML=ALG.map(([k,l])=>`<button data-a="${k}" class="${k===alg?'pri':''}" aria-pressed="${k===alg}">${l}</button>`).join('');
 $(P+'alg').querySelectorAll('button').forEach(b=>b.onclick=()=>{alg=b.dataset.a;draw()});
 const S=find('S'),G=find('G'),res=alg==='wastar'?gsearch(g,S,G,'astar',2):gsearch(g,S,G,alg);
 const seen=new Set(res.order.map(K)),onp=new Set((res.path||[]).map(K));let h='';
 for(let r=0;r<g.length;r++)for(let c=0;c<g[0].length;c++){const ch=g[r][c],x=1+c*30,y=1+r*30,k=r+','+c;
  let fill=ch==='#'?'var(--ink)':ch==='~'?'var(--acc)':'var(--bg2)',op=ch==='~'?0.28:1;
  h+=`<rect data-r="${r}" data-c="${c}" tabindex="0" x="${x}" y="${y}" width="29" height="29" rx="4" style="fill:${fill};opacity:${op};cursor:pointer"><title>row ${r+1}, column ${c+1}</title></rect>`;
  if(seen.has(k)&&ch!=='#')h+=`<rect x="${x+5}" y="${y+5}" width="19" height="19" rx="3" style="fill:var(--hot);opacity:.18;pointer-events:none"/>`;
  if(onp.has(k))h+=`<circle cx="${x+14.5}" cy="${y+14.5}" r="6" style="fill:var(--hot);pointer-events:none"/>`;
  if(ch==='S'||ch==='G')h+=`<text x="${x+14.5}" y="${y+20}" text-anchor="middle" style="font:700 15px var(--f-body);fill:var(--ink);pointer-events:none">${ch}</text>`}
 const svg=$(P);svg.innerHTML=h;
 svg.querySelectorAll('rect[data-r]').forEach(el=>{const go=()=>{const r=+el.dataset.r,c=+el.dataset.c,ch=g[r][c];if(ch==='S'||ch==='G')return;g[r][c]=ch==='.'?'#':ch==='#'?'~':'.';draw()};el.onclick=go;el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}}});
 $(P+'res').innerHTML=res.path?`<div><span>Cells expanded</span><b class="big">${res.exp}</b></div><div><span>Path length</span><b class="num">${res.steps} steps</b></div><div><span>Path cost</span><b class="num">${res.cost}</b></div>`:`<div><span>Cells expanded</span><b class="big">${res.exp}</b></div><div><span>Path</span><b class="num">none: the goal is walled off</b></div>`;
}
$(P+'reset').onclick=()=>{g=ROWS0.map(r=>r.split(''));draw()};
if($(P+'clear'))$(P+'clear').onclick=()=>{g=g.map(r=>r.map(ch=>ch==='#'||ch==='~'?'.':ch));draw()};
draw();
'''
