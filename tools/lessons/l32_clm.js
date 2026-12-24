// Tiny character model in plain JavaScript: pre-norm RMSNorm, RoPE, SwiGLU, tied embedding, with a key-value cache.
const CLM={};
CLM.load=async function(url){
 const buf=await (await fetch(url)).arrayBuffer(),dv=new DataView(buf);
 const hl=dv.getUint32(4,true),H=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,8,hl))),base=8+hl,W={};
 for(const t of H.tensors){const n=t.shape.reduce((a,b)=>a*b,1);
  if(t.f!==undefined){W[t.name]=new Float32Array(buf.slice(base+t.f,base+t.f+4*n));continue}
  const q=new Int8Array(buf,base+t.q,n),s=new Float32Array(buf.slice(base+t.s,base+t.s+4*t.shape[0])),w=new Float32Array(n),c=t.shape[1];
  for(let r=0;r<t.shape[0];r++){const sc=s[r];for(let j=0;j<c;j++)w[r*c+j]=q[r*c+j]*sc}W[t.name]=w}
 const m={cfg:H.cfg,chars:H.chars,W,bytes:buf.byteLength};m.stoi={};[...H.chars].forEach((c,i)=>m.stoi[c]=i);
 const hd=H.cfg.d/H.cfg.h;m.inv=new Float32Array(hd/2);for(let i=0;i<hd/2;i++)m.inv[i]=Math.pow(10000,-2*i/hd);
 CLM.reset(m);return m};
CLM.reset=function(m){const {d,layers,ctx}=m.cfg;m.K=[];m.V=[];for(let l=0;l<layers;l++){m.K.push(new Float32Array(ctx*d));m.V.push(new Float32Array(ctx*d))}m.pos=0};
function mv(W,x,rows,cols,out){for(let r=0;r<rows;r++){let s=0;const o=r*cols;for(let j=0;j<cols;j++)s+=W[o+j]*x[j];out[r]=s}return out}
function rms(x,w){let s=0;for(const v of x)s+=v*v;const k=1/Math.sqrt(s/x.length+1e-5),o=new Float32Array(x.length);for(let i=0;i<x.length;i++)o[i]=x[i]*k*w[i];return o}
function ropeAt(v,p,m){const hd=m.cfg.d/m.cfg.h;for(let h=0;h<m.cfg.h;h++)for(let i=0;i<hd/2;i++){const a=p*m.inv[i],c=Math.cos(a),s=Math.sin(a),j=h*hd+2*i,x1=v[j],x2=v[j+1];v[j]=x1*c-x2*s;v[j+1]=x1*s+x2*c}}
// feed one token at the next position; returns the logits for the token after it
CLM.step=function(m,tok){const {d,h,ff,layers}=m.cfg,W=m.W,p=m.pos,hd=d/h;let x=W['emb.weight'].slice(tok*d,tok*d+d);
 const q=new Float32Array(d),k=new Float32Array(d),v=new Float32Array(d),y=new Float32Array(d),t=new Float32Array(d),g=new Float32Array(ff),u=new Float32Array(ff),sc=new Float32Array(p+1);
 for(let l=0;l<layers;l++){const P='blocks.'+l+'.';let a=rms(x,W[P+'n1.w']);
  mv(W[P+'q.weight'],a,d,d,q);mv(W[P+'k.weight'],a,d,d,k);mv(W[P+'v.weight'],a,d,d,v);ropeAt(q,p,m);ropeAt(k,p,m);
  m.K[l].set(k,p*d);m.V[l].set(v,p*d);
  for(let hh=0;hh<h;hh++){const o=hh*hd;let mx=-1e30;
   for(let s=0;s<=p;s++){let z=0;for(let j=0;j<hd;j++)z+=q[o+j]*m.K[l][s*d+o+j];z/=Math.sqrt(hd);sc[s]=z;if(z>mx)mx=z}
   let tot=0;for(let s=0;s<=p;s++){sc[s]=Math.exp(sc[s]-mx);tot+=sc[s]}
   for(let j=0;j<hd;j++){let acc=0;for(let s=0;s<=p;s++)acc+=sc[s]*m.V[l][s*d+o+j];y[o+j]=acc/tot}}
  mv(W[P+'o.weight'],y,d,d,t);for(let i=0;i<d;i++)x[i]+=t[i];
  const b=rms(x,W[P+'n2.w']);mv(W[P+'gate.weight'],b,ff,d,g);mv(W[P+'up.weight'],b,ff,d,u);
  for(let i=0;i<ff;i++)g[i]=g[i]/(1+Math.exp(-g[i]))*u[i];mv(W[P+'down.weight'],g,d,ff,t);for(let i=0;i<d;i++)x[i]+=t[i]}
 const z=rms(x,W['norm.w']),V=m.chars.length,lg=new Float32Array(V);mv(W['emb.weight'],z,V,d,lg);m.pos++;return lg};
// run a whole prompt through (keeping at most the last ctx-32 characters), return the last logits
CLM.prime=function(m,text){CLM.reset(m);const ids=[...text].map(c=>m.stoi[c]).filter(i=>i!==undefined).slice(-(m.cfg.ctx-32));let lg=null;for(const i of ids)lg=CLM.step(m,i);return {lg,used:ids.length}};
if(typeof module!=='undefined')module.exports=CLM;
