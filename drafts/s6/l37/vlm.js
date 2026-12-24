// A tiny vision-language model in plain JavaScript: a small CNN turns a 32 x 128 picture into 64 picture tokens,
// and a 3-block transformer writes the text one character at a time, seeing the whole picture first (prefix).
const VLM={};
VLM.load=async function(url){const buf=await (await fetch(url)).arrayBuffer(),dv=new DataView(buf),hl=dv.getUint32(4,true),H=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,8,hl))),base=8+hl,W={};
 for(const t of H.tensors){const n=t.shape.reduce((a,b)=>a*b,1);
  if(H.dtype==='f16'){const h=new Uint16Array(buf.slice(base+t.off,base+t.off+2*n)),f=new Float32Array(n);for(let i=0;i<n;i++)f[i]=VLM.half(h[i]);W[t.name]=f}
  else W[t.name]=new Float32Array(buf.slice(base+t.off,base+t.off+4*n))}
 return {W,cfg:H.cfg,chars:H.chars,bytes:buf.byteLength}};
VLM.half=function(h){const s=h&0x8000?-1:1,e=(h>>10)&31,m=h&1023;return e===0?s*m*Math.pow(2,-24):e===31?(m?NaN:s*Infinity):s*(1+m/1024)*Math.pow(2,e-15)};
const gelu=x=>0.5*x*(1+VLM_erf(x/Math.SQRT2));
function VLM_erf(x){const s=Math.sign(x);x=Math.abs(x);const t=1/(1+0.3275911*x);return s*(1-((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x))}
function lnorm(x,w,b){const n=x.length;let m=0;for(const v of x)m+=v;m/=n;let s=0;for(const v of x)s+=(v-m)*(v-m);const k=1/Math.sqrt(s/n+1e-5),o=new Float32Array(n);for(let i=0;i<n;i++)o[i]=(x[i]-m)*k*w[i]+b[i];return o}
function linear(W,b,x,o,i){const y=new Float32Array(o);for(let r=0;r<o;r++){let s=b[r];const off=r*i;for(let j=0;j<i;j++)s+=W[off+j]*x[j];y[r]=s}return y}
function conv(inp,C,Hh,Ww,w,b,O){const out=new Float32Array(O*Hh*Ww);for(let o=0;o<O;o++)for(let y=0;y<Hh;y++)for(let x=0;x<Ww;x++){let s=b[o];
 for(let c=0;c<C;c++)for(let dy=-1;dy<=1;dy++){const yy=y+dy;if(yy<0||yy>=Hh)continue;for(let dx=-1;dx<=1;dx++){const xx=x+dx;if(xx<0||xx>=Ww)continue;s+=w[((o*C+c)*3+dy+1)*3+dx+1]*inp[(c*Hh+yy)*Ww+xx]}}
 out[(o*Hh+y)*Ww+x]=s>0?s:0}return out}
function pool(inp,C,Hh,Ww){const h=Hh/2,w=Ww/2,o=new Float32Array(C*h*w);for(let c=0;c<C;c++)for(let y=0;y<h;y++)for(let x=0;x<w;x++){let m=-1e30;for(let a=0;a<2;a++)for(let b=0;b<2;b++)m=Math.max(m,inp[(c*Hh+2*y+a)*Ww+2*x+b]);o[(c*h+y)*w+x]=m}return o}
// picture: Float32Array(32*128), values 0..1. Returns picture tokens (64 x d).
VLM.see=function(M,pic){const W=M.W,d=M.cfg.d;let f=pool(conv(pic,1,32,128,W['c1.weight'],W['c1.bias'],16),16,32,128);f=pool(conv(f,16,16,64,W['c2.weight'],W['c2.bias'],32),32,16,64);
 const toks=[];for(let r=0;r<4;r++)for(let q=0;q<16;q++){const v=new Float32Array(128);for(let ch=0;ch<32;ch++)for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++)v[ch*4+dy*2+dx]=f[(ch*8+r*2+dy)*32+q*2+dx];
  const t=linear(W['col.weight'],W['col.bias'],v,d,128),p=r*16+q;for(let j=0;j<d;j++)t[j]+=W['ppos'][p*d+j];toks.push(t)}return toks};
function attend(q,K,V,h,hd,n){const d=h*hd,y=new Float32Array(d),att=new Float32Array(n);
 for(let hh=0;hh<h;hh++){const sc=new Float32Array(n);let mx=-1e30;for(let j=0;j<n;j++){let z=0;for(let k=0;k<hd;k++)z+=q[hh*hd+k]*K[j][hh*hd+k];z/=Math.sqrt(hd);sc[j]=z;if(z>mx)mx=z}
  let s=0;for(let j=0;j<n;j++){sc[j]=Math.exp(sc[j]-mx);s+=sc[j]}for(let j=0;j<n;j++){const p=sc[j]/s;att[j]+=p/h;for(let k=0;k<hd;k++)y[hh*hd+k]+=p*V[j][hh*hd+k]}}return {y,att}}
function block(M,l,X,Kp,Vp){const W=M.W,{d,h}=M.cfg,hd=d/h,P='blocks.'+l+'.',ff=M.cfg.ff;
 const qkv=X.map(x=>linear(W[P+'qkv.weight'],W[P+'qkv.bias'],lnorm(x,W[P+'n1.weight'],W[P+'n1.bias']),3*d,d));
 const K=qkv.map(v=>v.slice(d,2*d)),V=qkv.map(v=>v.slice(2*d)),out=[],atts=[];
 for(let i=0;i<X.length;i++){const KK=Kp?Kp.concat(K.slice(0,i+1)):K,VV=Vp?Vp.concat(V.slice(0,i+1)):V;const r=attend(qkv[i].slice(0,d),KK,VV,h,hd,KK.length);atts.push(r.att);
  const o=linear(W[P+'o.weight'],W[P+'o.bias'],r.y,d,d),x=X[i].map((v,j)=>v+o[j]),f=linear(W[P+'f1.weight'],W[P+'f1.bias'],lnorm(x,W[P+'n2.weight'],W[P+'n2.bias']),ff,d).map(gelu),g=linear(W[P+'f2.weight'],W[P+'f2.bias'],f,d,ff);out.push(x.map((v,j)=>v+g[j]))}
 return {out,K,V,atts}}
// Read the text in a picture; returns {text, attn: per character, the last block's attention to the 64 picture tokens}
VLM.read=function(M,pic){const W=M.W,{d,layers}=M.cfg,NP=64,chars=M.chars,BOS=chars.length,EOS=chars.length+1;
 let Xp=VLM.see(M,pic);const PK=[],PV=[];
 for(let l=0;l<layers;l++){const r=block(M,l,Xp,null,null);PK.push(r.K);PV.push(r.V);Xp=r.out}   // picture tokens see only the picture: computed once
 const toks=[BOS];let text='';const attn=[],probs=[];
 for(let step=0;step<=12;step++){let X=toks.map((t,i)=>{const e=W['emb.weight'].slice(t*d,t*d+d);for(let j=0;j<d;j++)e[j]+=W['tpos'][i*d+j];return e});let last=null;
  for(let l=0;l<layers;l++){const r=block(M,l,X,PK[l],PV[l]);X=r.out;last=r.atts[r.atts.length-1]}
  const z=linear(W['head.weight'],W['head.bias'],lnorm(X[X.length-1],W['norm.weight'],W['norm.bias']),chars.length+2,d);let b=0;for(let j=1;j<z.length;j++)if(z[j]>z[b])b=j;let se=0;for(const v of z)se+=Math.exp(v-z[b]);
  if(b===EOS||b===BOS)break;text+=chars[b];probs.push(1/se);attn.push(Array.from(last.slice(0,NP)));toks.push(b)}
 return {text,attn,probs}};
if(typeof module!=='undefined')module.exports=VLM;
