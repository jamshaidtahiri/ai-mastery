const fs=require('fs');global.fetch=async u=>({arrayBuffer:async()=>{const b=fs.readFileSync(u);return b.buffer.slice(b.byteOffset,b.byteOffset+b.length)}});
const DDPM=require('./ddpm.js');
(async()=>{const M=await DDPM.load('ddpm-digits.bin');const out=[];const t0=Date.now();
 for(let c=0;c<10;c++)for(let s=0;s<5;s++)out.push({c,x:Array.from(DDPM.sample(M,c,100*c+s))});
 console.log('ms per digit',((Date.now()-t0)/50).toFixed(0));fs.writeFileSync('js_samples.json',JSON.stringify(out))})();
