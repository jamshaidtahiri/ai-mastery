/* Course site behaviour: menu, reading progress, section tracking and "continue where you left off".
   Plain JavaScript, no libraries. Progress is kept only in this browser (localStorage). */
{
const doc=document.documentElement;doc.classList.add('js');
/* ?theme=dark or ?theme=light shows one theme for this visit; otherwise the device setting decides */
{const t=new URLSearchParams(location.search).get('theme');if(t==='dark'||t==='light')doc.dataset.theme=t}
const KEY='am.progress.v1';
const load=()=>{try{return JSON.parse(localStorage.getItem(KEY))||{}}catch(e){return {}}};
const save=d=>{try{localStorage.setItem(KEY,JSON.stringify(d))}catch(e){}};
/* site root, worked out from this script's own address, so it works on GitHub Pages and from disk */
const me=document.currentScript||document.querySelector('script[src$="assets/site.js"]');
const root=me?new URL('../',me.src):new URL('./',location.href);
const rel=u=>{const s=new URL(u,location.href).href;return s.startsWith(root.href)?s.slice(root.href.length):s};

function menu(){
 const top=document.querySelector('.am-top'),btn=top&&top.querySelector('.am-menu');if(!btn)return;
 const set=o=>{top.classList.toggle('open',o);btn.setAttribute('aria-expanded',o)};
 btn.addEventListener('click',()=>set(!top.classList.contains('open')));
 document.addEventListener('keydown',e=>{if(e.key==='Escape'&&top.classList.contains('open')){set(false);btn.focus()}});
 document.addEventListener('click',e=>{if(!top.contains(e.target))set(false)});
 top.querySelectorAll('.am-links a').forEach(a=>a.addEventListener('click',()=>set(false)));
}

function lesson(){
 const b=document.body,id=b.dataset.lesson;if(!id)return;
 const title=b.dataset.title||document.title,page=rel(location.href.split(/[?#]/)[0]);
 const links=[...document.querySelectorAll('.am-toc a[href^="#"]')];
 const secs=links.map(a=>document.getElementById(a.getAttribute('href').slice(1))).filter(Boolean);
 const data=load();data.seen=data.seen||{};const ids=new Set(secs.map(x=>x.id)),seen=new Set((data.seen[id]||[]).filter(x=>ids.has(x)));
 const phases=[...document.querySelectorAll('.am-route li[data-secs]')],cnt=document.getElementById('am-route-count');
 const mark=()=>{links.forEach(a=>a.classList.toggle('seen',seen.has(a.getAttribute('href').slice(1))));
  phases.forEach(li=>{const ids=li.dataset.secs.split(' '),n=ids.filter(x=>seen.has(x)).length;li.classList.toggle('done',n===ids.length);const c=li.querySelector('.rt-c');if(c)c.textContent=n?(n===ids.length?'All visited':n+' of '+ids.length+' visited'):''});
  if(cnt)cnt.textContent=seen.size?seen.size+' of '+secs.length+' visited':secs.length+' sections'};mark();
 let cur=null,t=0;
 const store=()=>{const d=load();d.seen=d.seen||{};d.seen[id]=[...seen];
  const a=cur&&links.find(l=>l.getAttribute('href')==='#'+cur.id);
  d.last={lesson:id,title,page,sec:cur?cur.id:'',secTitle:a?a.textContent.trim():'',total:secs.length,t:Date.now()};save(d)};
 const pick=()=>{
  const y=innerHeight*.35;let best=null;
  for(const s of secs){if(s.getBoundingClientRect().top<=y)best=s}
  if(best!==cur){cur=best;links.forEach(a=>{const on=cur&&a.getAttribute('href')==='#'+cur.id;if(on){a.setAttribute('aria-current','true');const ol=a.closest('ol');if(ol)ol.scrollLeft=a.parentElement.offsetLeft-(ol.clientWidth-a.offsetWidth)/2}else a.removeAttribute('aria-current')});
   if(cur){seen.add(cur.id);mark()}clearTimeout(t);t=setTimeout(store,400)}
 };
 const bar=document.querySelector('.am-read');
 const prog=()=>{if(!bar)return;const h=doc.scrollHeight-innerHeight;bar.style.setProperty('--p',h>0?Math.min(1,scrollY/h):0)};
 let raf=0;addEventListener('scroll',()=>{if(raf)return;raf=requestAnimationFrame(()=>{raf=0;pick();prog()})},{passive:true});
 addEventListener('resize',prog);pick();prog();
 /* the start button becomes "Continue: <section>" for someone coming back */
 const r=document.getElementById('am-resume'),again=document.getElementById('am-restart'),last=data.last;
 if(r&&last&&last.lesson===id&&last.sec&&last.sec!==(secs[0]&&secs[0].id)&&!location.hash&&scrollY<200){
  r.href='#'+last.sec;r.textContent='Continue: '+(last.secTitle||'where you stopped');if(again)again.hidden=false;
 }
}

function home(){
 const c=document.getElementById('am-continue');if(!c)return;
 const d=load(),last=d.last;if(!last||!last.page)return;
 /* open only the stage of the lesson last read (D5) */
 const nm=u=>String(u).replace(/index\.html$/,'').replace(/\/$/,''),a=[...document.querySelectorAll('details.ls a')].find(x=>nm(x.getAttribute('href'))===nm(last.page));
 if(a&&!location.hash){document.querySelectorAll('details.ls').forEach(x=>x.open=false);a.closest('details.ls').open=true}
 c.href=root.href+last.page+(last.sec?'#'+last.sec:'');
 c.querySelector('[data-k=title]').textContent=last.title;
 c.querySelector('[data-k=sec]').textContent=last.secTitle?'You were at: '+last.secTitle:'Pick up where you stopped';
 const tot=last.total||0,n=Math.min(tot,(d.seen&&d.seen[last.lesson]||[]).length),q=d.quiz&&d.quiz[last.lesson];
 c.querySelector('[data-k=pct]').textContent=(tot?n+' of '+tot+' sections visited':'')+(q?' · quiz '+q.right+' of '+q.total:'');
 const p=tot?Math.min(1,n/tot):0;
 const fg=c.querySelector('.fg');if(fg){const L=2*Math.PI*20;fg.style.strokeDasharray=L;fg.style.strokeDashoffset=L*(1-p)}
 c.hidden=false;
 const s=document.getElementById('am-start');if(s)s.hidden=true;
}

/* open a folded part (details) when a link points into it */
function folds(){
 const open=()=>{const h=decodeURIComponent(location.hash.slice(1));if(!h)return;const t=document.getElementById(h);if(!t)return;
  const d=t.closest('details')||t.querySelector('details.gf,details.ls');if(d&&!d.open){d.open=true;requestAnimationFrame(()=>t.scrollIntoView())}};
 addEventListener('hashchange',open);open();
}

/* offline use (D4): register the service worker, say on each page whether it is
   saved on this device, and let the home page save a whole stage */
const PAGES='am-pages';
const pkey=u=>{const x=new URL(u,location.href);x.search='';x.hash='';if(x.pathname.endsWith('/index.html'))x.pathname=x.pathname.slice(0,-10);return x.href};
function offline(){
 if(!('serviceWorker' in navigator)||!('caches' in window)||location.protocol!=='https:'&&location.hostname!=='localhost')return;
 navigator.serviceWorker.register(root.href+'sw.js').catch(()=>{});
 const foot=document.querySelector('.am-foot .am-wrap');
 if(foot&&!document.getElementById('am-off')&&!/offline\.html$/.test(location.pathname)){
  const p=document.createElement('p');p.id='am-off';p.className='am-off';foot.appendChild(p);
  const say=async()=>{const hit=await caches.open(PAGES).then(c=>c.match(pkey(location.href))).catch(()=>null);
   p.textContent=hit?'Saved on this device: this page opens without internet.':'Not saved on this device yet.';
   p.classList.toggle('ok',!!hit)};
  say();
  /* the first visit comes before the worker is running, so save this page directly */
  navigator.serviceWorker.ready.then(async()=>{const c=await caches.open(PAGES),k=pkey(location.href);
   if(navigator.onLine&&!(await c.match(k))){try{const r=await fetch(k);if(r.ok)await c.put(k,r)}catch(_){}}say()}).catch(()=>{});
 }
 if(!navigator.onLine){const b=document.createElement('div');b.className='am-offbar';b.setAttribute('role','status');b.textContent='You are offline. This is the copy saved on this device; the notebook lab, Colab and outside links need internet.';document.body.prepend(b)}
 document.querySelectorAll('.am-savep').forEach(async box=>{
  const det=box.closest('details.ls'),btn=box.querySelector('.am-save'),out=box.querySelector('.am-saved');box.hidden=false;
  const urls=()=>[...new Set([...det.querySelectorAll('.lessons a')].map(a=>pkey(a.href)))];
  const check=async()=>{const c=await caches.open(PAGES);let n=0;const us=urls();for(const u of us)if(await c.match(u))n++;return[n,us.length]};
  const show=([n,t])=>{out.textContent=n===t?'All '+t+' pages of this stage are saved on this device.':n?n+' of '+t+' pages saved.':'';btn.textContent=n===t?'Save again (updates the copies)':'Save this stage for offline'};
  show(await check());
  btn.addEventListener('click',async()=>{
   if(!navigator.onLine){out.textContent='Connect to the internet to save this stage.';return}
   btn.disabled=true;const c=await caches.open(PAGES),us=urls();let n=0,bad=0;
   for(const u of us){out.textContent='Saving '+(n+1)+' of '+us.length+'…';try{const r=await fetch(u,{cache:'no-cache'});if(r.ok){await c.put(u,r);n++}else bad++}catch(_){bad++}}
   btn.disabled=false;show(await check());if(bad)out.textContent+=' '+bad+' could not be saved; try again with a steady connection.';
  });
 });
}

const go=()=>{menu();folds();lesson();home();offline()};
document.readyState==='loading'?document.addEventListener('DOMContentLoaded',go):go();
}
