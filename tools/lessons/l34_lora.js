// LoRA in the browser: keep the base weights, and on demand set W = W0 + strength * scale * B A
const LORA={};
LORA.load=async function(m,buf){const dv=new DataView(buf),hl=dv.getUint32(4,true),H=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,8,hl))),base=8+hl;
 const ad={r:H.r,scale:H.scale,t:[]};
 for(const t of H.targets){const [l,n]=t.name.split('.'),key='blocks.'+l+'.'+n+'.weight';
  const A=new Float32Array(buf.slice(base+t.A[0],base+t.A[0]+4*t.A[1]*t.A[2])),B=new Float32Array(buf.slice(base+t.B[0],base+t.B[0]+4*t.B[1]*t.B[2]));
  const BA=new Float32Array(t.B[1]*t.A[2]);            // out x in, computed once
  for(let i=0;i<t.B[1];i++)for(let k=0;k<H.r;k++){const b=B[i*H.r+k];if(!b)continue;for(let j=0;j<t.A[2];j++)BA[i*t.A[2]+j]+=b*A[k*t.A[2]+j]}
  ad.t.push({key,BA,W0:m.W[key].slice()})}
 ad.params=H.targets.reduce((s,t)=>s+t.A[1]*t.A[2]+t.B[1]*t.B[2],0);return ad};
LORA.apply=function(m,ad,strength){for(const t of ad.t){const W=m.W[t.key],k=strength*ad.scale;for(let i=0;i<W.length;i++)W[i]=t.W0[i]+k*t.BA[i]}};
if(typeof module!=='undefined')module.exports=LORA;
