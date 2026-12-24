const TL=[[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]];
const twin=b=>{for(const[a,c,d]of TL)if(b[a]!=='.'&&b[a]===b[c]&&b[c]===b[d])return b[a];return null};
const tmoves=b=>{const m=[];for(let i=0;i<9;i++)if(b[i]==='.')m.push(i);return m};
const tput=(b,i,p)=>b.slice(0,i)+p+b.slice(i+1),toth=p=>p==='X'?'O':'X';
function tmm(b,p,c){c.n++;const w=twin(b);if(w)return w==='X'?1:-1;const m=tmoves(b);if(!m.length)return 0;
 let v=p==='X'?-2:2;for(const i of m){const x=tmm(tput(b,i,p),toth(p),c);v=p==='X'?Math.max(v,x):Math.min(v,x)}return v}
function tab(b,p,a,be,c){c.n++;const w=twin(b);if(w)return w==='X'?1:-1;const m=tmoves(b);if(!m.length)return 0;
 if(p==='X'){let v=-2;for(const i of m){v=Math.max(v,tab(tput(b,i,p),'O',a,be,c));a=Math.max(a,v);if(a>=be)break}return v}
 let v=2;for(const i of m){v=Math.min(v,tab(tput(b,i,p),'X',a,be,c));be=Math.min(be,v);if(a>=be)break}return v}
