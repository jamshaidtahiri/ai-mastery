// DDPM sampling (Ho, Jain and Abbeel 2020, Algorithm 2) in plain JavaScript, with the course's small denoiser.
const DDPM={};
DDPM.T=1000;DDPM.beta=Array.from({length:1000},(_,i)=>1e-4+(0.02-1e-4)*i/999);DDPM.alpha=DDPM.beta.map(b=>1-b);
DDPM.abar=[];{let p=1;for(const a of DDPM.alpha){p*=a;DDPM.abar.push(p)}}
DDPM.randn=function(rng){let u=0,v=0;while(u===0)u=rng();while(v===0)v=rng();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)};
DDPM.rng=function(seed){let s=seed>>>0;return()=>{s+=0x6D2B79F5;let t=s;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296}};
function dlin(W,b,x,o,i){const y=new Float32Array(o);for(let r=0;r<o;r++){let s=b[r];const off=r*i;for(let j=0;j<i;j++)s+=W[off+j]*x[j];y[r]=s}return y}
const silu=v=>v/(1+Math.exp(-v));
DDPM.eps=function(M,x,t,c){const te=new Float32Array(64);for(let k=0;k<32;k++){const f=Math.exp(-Math.log(10000)*k/32);te[k]=Math.sin(t*f);te[32+k]=Math.cos(t*f)}
 const inp=new Float32Array(160);inp.set(x,0);inp.set(te,64);inp.set(M.lab.subarray(c*32,c*32+32),128);
 let h=dlin(M.w0,M.b0,inp,256,160).map(silu);h=dlin(M.w1,M.b1,h,256,256).map(silu);h=dlin(M.w2,M.b2,h,256,256).map(silu);return dlin(M.w3,M.b3,h,64,256)};
// Run Algorithm 2 for digit c; onStep(t, x) is called at the steps in `keep`
DDPM.sample=function(M,c,seed,keep,onStep){const rng=DDPM.rng(seed);let x=new Float32Array(64).map(()=>DDPM.randn(rng));
 for(let t=999;t>=0;t--){const e=DDPM.eps(M,x,t,c),k=DDPM.beta[t]/Math.sqrt(1-DDPM.abar[t]),ia=1/Math.sqrt(DDPM.alpha[t]),sb=Math.sqrt(DDPM.beta[t]);
  for(let i=0;i<64;i++){x[i]=(x[i]-k*e[i])*ia;if(t>0)x[i]+=sb*DDPM.randn(rng)}if(keep&&keep.has(t)&&onStep)onStep(t,x.slice())}
 return x.map(v=>Math.max(-1,Math.min(1,v)))};
DDPM.load=async function(url){const buf=await (await fetch(url)).arrayBuffer(),dv=new DataView(buf),hl=dv.getUint32(4,true),H=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,8,hl))),base=8+hl,M={};
 for(const t of H.tensors){const n=t.shape.reduce((a,b)=>a*b,1);M[t.name]=new Float32Array(buf.slice(base+t.off,base+t.off+4*n))}return M};
if(typeof module!=='undefined')module.exports=DDPM;
