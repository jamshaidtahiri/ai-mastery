const fs=require('fs');global.fetch=async u=>({arrayBuffer:async()=>{const b=fs.readFileSync(u);return b.buffer.slice(b.byteOffset,b.byteOffset+b.length)}});
const VLM=require('./vlm.js');
(async()=>{const M=await VLM.load('reader.bin');const L=JSON.parse(fs.readFileSync('lab_pics.json'));let ok=0;const t0=Date.now();
 for(let i=0;i<L.pics.length;i++){const pic=Float32Array.from(L.pics[i],v=>v/255);const r=VLM.read(M,pic);if(r.text===L.texts[i])ok++;if(i<6)console.log(L.texts[i],'->',r.text,r.attn.length)}
 console.log('right',ok,'of',L.pics.length,'ms each',((Date.now()-t0)/L.pics.length).toFixed(1))})();
