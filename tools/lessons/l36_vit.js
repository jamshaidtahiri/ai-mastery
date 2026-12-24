// A tiny Vision Transformer in plain JavaScript: 2 x 2 patches of an 8 x 8 digit, a class token, learned positions,
// pre-norm encoder blocks (as PyTorch's TransformerEncoderLayer with norm_first), a head on the class token.
const VIT={};
VIT.erf=x=>{const s=Math.sign(x);x=Math.abs(x);const t=1/(1+0.3275911*x);return s*(1-((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x))};
VIT.gelu=x=>0.5*x*(1+VIT.erf(x/Math.SQRT2));
function ln(x,w,b){const n=x.length;let m=0;for(const v of x)m+=v;m/=n;let s=0;for(const v of x)s+=(v-m)*(v-m);const k=1/Math.sqrt(s/n+1e-5);return x.map((v,i)=>(v-m)*k*w[i]+b[i])}
function lin(W,b,x,o,i){const y=new Float64Array(o);for(let r=0;r<o;r++){let s=b?b[r]:0;for(let j=0;j<i;j++)s+=W[r*i+j]*x[j];y[r]=s}return y}
// img: 64 numbers 0..1, row by row. Returns {probs, attn (last layer, class token -> 16 patches, heads averaged)}
VIT.run=function(M,img){const {d,heads,layers,mlp,patch}=M.cfg,g=8/patch,n=g*g,hd=d/heads;let T=[];
 T.push(Float64Array.from(M.cls));
 for(let pr=0;pr<g;pr++)for(let pc=0;pc<g;pc++){const v=[];for(let a=0;a<patch;a++)for(let b=0;b<patch;b++)v.push(img[(pr*patch+a)*8+pc*patch+b]);T.push(lin(M.proj_w,M.proj_b,v,d,patch*patch))}
 T=T.map((t,i)=>t.map((v,j)=>v+M.pos[i*d+j]));let attn=null;
 for(let l=0;l<layers;l++){const L=M.L[l],A=T.map(t=>ln(t,L.n1w,L.n1b)),QKV=A.map(a=>lin(L.inw,L.inb,a,3*d,d)),O=[];
  const at=new Float64Array(n+1);
  for(let i=0;i<=n;i++){const y=new Float64Array(d);
   for(let h=0;h<heads;h++){const sc=[];let mx=-1e30;
    for(let j=0;j<=n;j++){let z=0;for(let k=0;k<hd;k++)z+=QKV[i][h*hd+k]*QKV[j][d+h*hd+k];z/=Math.sqrt(hd);sc.push(z);if(z>mx)mx=z}
    let s=0;for(let j=0;j<=n;j++){sc[j]=Math.exp(sc[j]-mx);s+=sc[j]}
    for(let j=0;j<=n;j++){const p=sc[j]/s;if(i===0)at[j]+=p/heads;for(let k=0;k<hd;k++)y[h*hd+k]+=p*QKV[j][2*d+h*hd+k]}}
   O.push(lin(L.outw,L.outb,y,d,d))}
  if(l===layers-1)attn=Array.from(at.slice(1));
  T=T.map((t,i)=>t.map((v,j)=>v+O[i][j]));
  T=T.map(t=>{const b=ln(t,L.n2w,L.n2b),h=lin(L.l1w,L.l1b,b,mlp,d).map(VIT.gelu),o=lin(L.l2w,L.l2b,h,d,mlp);return t.map((v,j)=>v+o[j])})}
 const z=lin(M.head_w,M.head_b,ln(T[0],M.nw,M.nb),10,d),mx=Math.max(...z),e=z.map(v=>Math.exp(v-mx)),s=e.reduce((a,b)=>a+b,0);
 return {probs:e.map(v=>v/s),attn}};
if(typeof module!=='undefined')module.exports=VIT;
