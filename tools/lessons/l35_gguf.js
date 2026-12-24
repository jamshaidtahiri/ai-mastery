// Read a GGUF file's header, metadata and tensor table (the layout of the GGUF spec, version 3)
const GGUF={};
GGUF.TYPES={0:['F32',1,4],1:['F16',1,2],2:['Q4_0',32,18],6:['Q5_0',32,22],8:['Q8_0',32,34],12:['Q4_K',256,144],14:['Q6_K',256,210]};
GGUF.read=function(buf){const dv=new DataView(buf);let p=0;const td=new TextDecoder();
 const u32=()=>{const v=dv.getUint32(p,true);p+=4;return v},u64=()=>{const v=Number(dv.getBigUint64(p,true));p+=8;return v};
 const str=()=>{const n=u64(),s=td.decode(new Uint8Array(buf,p,n));p+=n;return s};
 const val=t=>{switch(t){case 0:return dv.getUint8(p++);case 1:return dv.getInt8(p++);case 2:p+=2;return dv.getUint16(p-2,true);case 3:p+=2;return dv.getInt16(p-2,true);
  case 4:return u32();case 5:p+=4;return dv.getInt32(p-4,true);case 6:p+=4;return dv.getFloat32(p-4,true);case 7:return !!dv.getUint8(p++);case 8:return str();
  case 9:{const at=u32(),n=u64(),a=[];for(let i=0;i<n;i++)a.push(val(at));return a}case 10:return u64();case 11:p+=8;return Number(dv.getBigInt64(p-8,true));case 12:p+=8;return dv.getFloat64(p-8,true)}throw new Error('type '+t)};
 const magic=td.decode(new Uint8Array(buf,0,4));p=4;const version=u32(),nt=u64(),nkv=u64(),kv=[];
 for(let i=0;i<nkv;i++){const k=str(),t=u32();kv.push([k,t,val(t)])}
 const tensors=[];for(let i=0;i<nt;i++){const name=str(),nd=u32(),dims=[];for(let j=0;j<nd;j++)dims.push(u64());const type=u32(),off=u64();
  const n=dims.reduce((a,b)=>a*b,1),T=GGUF.TYPES[type]||['type '+type,1,0];tensors.push({name,dims,type:T[0],n,bytes:n/T[1]*T[2],off})}
 const al=(kv.find(x=>x[0]==='general.alignment')||[0,0,32])[2],data=Math.ceil(p/al)*al;
 return {magic,version,nt,nkv,kv,tensors,headerBytes:p,dataStart:data,total:buf.byteLength}};
if(typeof module!=='undefined')module.exports=GGUF;
