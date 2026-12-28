/* Course site behaviour: menu, reading progress, section tracking and "continue where you left off".
   Plain JavaScript, no libraries. Progress is kept only in this browser (localStorage). */
{
const doc=document.documentElement;doc.classList.add('js');
/* ?theme=dark or ?theme=light shows one theme for this visit; otherwise the device setting decides */
{const t=new URLSearchParams(location.search).get('theme');if(t==='dark'||t==='light')doc.dataset.theme=t}
const KEY='am.progress.v2';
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
 const toc=document.querySelector('.am-toc');
 if(toc&&!toc.querySelector('.am-tocpin')){const pin=document.createElement('button');pin.type='button';pin.className='am-tocpin';pin.setAttribute('aria-expanded','false');
  pin.setAttribute('aria-label','Sections in this lesson: keep the list open');
  pin.innerHTML='<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M7 5h9M7 10h9M7 15h9" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="3.5" cy="5" r="1.3" fill="currentColor"/><circle cx="3.5" cy="10" r="1.3" fill="currentColor"/><circle cx="3.5" cy="15" r="1.3" fill="currentColor"/></svg><span>On this page</span>';
  toc.prepend(pin);
  const setOpen=o=>{toc.classList.toggle('open',o);pin.setAttribute('aria-expanded',String(o));pin.setAttribute('aria-label',o?'Sections in this lesson: close the list':'Sections in this lesson: keep the list open')};
  pin.addEventListener('click',e=>{e.stopPropagation();setOpen(!toc.classList.contains('open'))});
  document.addEventListener('click',e=>{if(!toc.contains(e.target))setOpen(false)});
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&toc.classList.contains('open')){setOpen(false);pin.focus()}});
  toc.addEventListener('click',e=>{const a=e.target.closest('a');if(a){setOpen(false);if(e.detail>0)a.blur()}})}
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

function startOver(){
 const r=document.getElementById('am-reset');if(!r)return;
 const d=load();if(!Object.keys(d).length)return;r.hidden=false;
 const q=k=>r.querySelector('[data-k='+k+']'),ask=q('ask'),cf=q('confirm');
 ask.addEventListener('click',()=>{ask.hidden=true;cf.hidden=false;q('no').focus()});
 q('no').addEventListener('click',()=>{cf.hidden=true;ask.hidden=false;ask.focus()});
 q('yes').addEventListener('click',()=>{
  /* keep one copy of the old marks under another key, so they could be brought back; nothing reads it */
  try{const v=localStorage.getItem(KEY);if(v)localStorage.setItem(KEY+'.before-start-over',v);localStorage.removeItem(KEY)}catch(e){}
  cf.hidden=true;q('done').hidden=false;
  const c=document.getElementById('am-continue'),s=document.getElementById('am-start');if(c)c.hidden=true;if(s)s.hidden=false;
  if(s)s.focus();
 });
}
function home(){
 startOver();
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

/* ---------- night lab layer: theme switch, keyboard search, course sidebar, entrance ---------- */
const ICON={search:'<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="9" cy="9" r="5.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M13.2 13.2 17 17" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
 sun:'<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="3.6" fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M10 1.8v2.2M10 16v2.2M1.8 10H4M16 10h2.2M4.2 4.2l1.6 1.6M14.2 14.2l1.6 1.6M4.2 15.8l1.6-1.6M14.2 5.8l1.6-1.6" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>',
 moon:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M16.5 12.6A7 7 0 0 1 7.4 3.5a7 7 0 1 0 9.1 9.1Z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg>'};
const getJSON=u=>fetch(root.href+u).then(r=>r.ok?r.json():null).catch(()=>null);
function tools(){
 const top=document.querySelector('.am-top');if(!top||top.querySelector('.am-tools'))return;
 const box=document.createElement('div');box.className='am-tools';
 box.innerHTML=`<button type="button" class="am-search" aria-haspopup="dialog" aria-label="Search lessons and words (press /)">${ICON.search}<span>Search lessons and words</span><kbd>/</kbd></button><button type="button" class="am-theme"></button>`;
 const brand=top.querySelector('.am-brand');brand.after(box);
 const tb=box.querySelector('.am-theme');
 try{const q=new URLSearchParams(location.search).get('theme');if(q==='light'||q==='dark')doc.dataset.theme=q}catch(e){}
 const paint=()=>{const t=doc.dataset.theme||'dark';document.querySelectorAll('meta[name=theme-color]').forEach(m=>m.content=t==='dark'?'#070a12':'#f7f9fc');tb.innerHTML=t==='dark'?ICON.sun:ICON.moon;tb.setAttribute('aria-label',t==='dark'?'Switch to the light theme':'Switch to the dark theme');tb.title=tb.getAttribute('aria-label')};
 tb.addEventListener('click',()=>{const t=(doc.dataset.theme||'dark')==='dark'?'light':'dark';doc.dataset.theme=t;try{localStorage.setItem('am.theme',t)}catch(e){}paint()});
 paint();
 box.querySelector('.am-search').addEventListener('click',palette);
 document.addEventListener('keydown',e=>{const tag=(e.target.tagName||'').toLowerCase(),typing=tag==='input'||tag==='textarea'||e.target.isContentEditable;
  if((e.key==='/'&&!typing)||((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k')){e.preventDefault();palette()}});
}
let PAL=null,IDX=null;
async function palette(){
 if(!PAL){PAL=document.createElement('div');PAL.className='am-pal';PAL.hidden=true;PAL.setAttribute('role','dialog');PAL.setAttribute('aria-modal','true');PAL.setAttribute('aria-label','Search the course');
  PAL.innerHTML='<div class="box"><input type="search" placeholder="Search lessons, sections and words…" aria-label="Search the course" autocomplete="off" role="combobox" aria-expanded="true" aria-controls="am-pal-list"><ul id="am-pal-list" role="listbox"></ul><div class="hint"><span><kbd>↑</kbd> <kbd>↓</kbd> move</span><span><kbd>Enter</kbd> open</span><span><kbd>Esc</kbd> close</span></div></div>';
  document.body.appendChild(PAL);
  const inp=PAL.querySelector('input'),ul=PAL.querySelector('ul');let sel=0,res=[];
  const close=()=>{PAL.hidden=true;document.removeEventListener('keydown',trap,true);if(PAL._back)PAL._back.focus()};
  const draw=()=>{const q=inp.value.trim().toLowerCase();
   if(!IDX){ul.innerHTML='<li class="empty">Loading…</li>';return}
   if(!q){const d=load(),last=d.last;res=IDX.filter(x=>x.k==='lesson'||x.k==='page').slice(0,14);if(last&&last.page)res.unshift({k:'resume',t:last.title,s:'Continue where you left off',u:last.page+(last.sec?'#'+last.sec:'')})}
   else{const ws=q.split(/\s+/);res=IDX.map(x=>{const t=x.t.toLowerCase(),s=(x.s||'').toLowerCase();let sc=0;
     for(const w of ws){if(t.startsWith(w))sc+=6;else if(t.includes(' '+w))sc+=4;else if(t.includes(w))sc+=3;else if(s.includes(w))sc+=1;else return null}
     return [sc+(x.k==='lesson'?2:x.k==='word'?1:0),x]}).filter(Boolean).sort((a,b)=>b[0]-a[0]).slice(0,30).map(a=>a[1])}
   sel=Math.min(sel,Math.max(0,res.length-1));
   const kind={lesson:'Lesson',section:'Section',word:'Word',page:'Page',cheat:'Cheat sheet',paper:'Paper',resume:'Continue'};
   ul.innerHTML=res.length?res.map((x,i)=>`<li role="presentation"><a role="option" id="am-o${i}" href="${root.href+x.u}" aria-selected="${i===sel}"><span>${kind[x.k]||x.k}</span><b>${x.t.replace(/</g,'&lt;')}</b><small>${(x.s||'').replace(/</g,'&lt;')}</small></a></li>`).join(''):'<li class="empty">Nothing matches. Try fewer or shorter words.</li>';
   inp.setAttribute('aria-activedescendant',res.length?'am-o'+sel:'');
   const a=ul.querySelector('[aria-selected=true]');if(a)a.scrollIntoView({block:'nearest'})};
  const trap=e=>{if(PAL.hidden)return;
   if(e.key==='Escape'){e.preventDefault();close()}
   else if(e.key==='ArrowDown'){e.preventDefault();sel=Math.min(sel+1,res.length-1);draw()}
   else if(e.key==='ArrowUp'){e.preventDefault();sel=Math.max(sel-1,0);draw()}
   else if(e.key==='Enter'&&res[sel]){e.preventDefault();location.href=root.href+res[sel].u;close()}
   else if(e.key==='Tab'){e.preventDefault();inp.focus()}};
  PAL._open=()=>{PAL.hidden=false;inp.value='';sel=0;draw();inp.focus();document.addEventListener('keydown',trap,true)};
  inp.addEventListener('input',()=>{sel=0;draw()});
  PAL.addEventListener('click',e=>{if(e.target===PAL)close();if(e.target.closest('a'))close()});
  PAL._draw=draw}
 PAL._back=document.activeElement;PAL._open();
 if(!IDX){IDX=await getJSON('assets/search.json')||[];PAL._draw()}
}
async function sidebar(){
 const b=document.body,id=b.dataset.lesson;if(!id||document.querySelector('.am-side'))return;
 const c=await getJSON('assets/course.json');if(!c)return;
 const d=load(),here=rel(location.href.split(/[?#]/)[0]);
 const nav=document.createElement('nav');nav.className='am-side';nav.setAttribute('aria-label','All lessons');
 nav.id='am-side';
 let h='<div class="am-sidehead"><h2>Course</h2><button type="button" class="am-sidehide" aria-controls="am-side" aria-expanded="true" title="Hide the course panel (press [ )"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M12.5 4.5 7 10l5.5 5.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg><span>Hide</span></button></div>';
 for(const st of c.stages){const live=st.lessons.filter(l=>l.url).length,mine=st.lessons.some(l=>l.url===here||l.papers.some(p=>p.url===here))||(st.project&&st.project.url===here);
  h+=`<details${mine?' open':''}><summary><span class="n">${st.n}.</span><span class="t">${st.name}</span><small aria-label="${live} of ${st.lessons.length} lessons live">${live}/${st.lessons.length}</small></summary><ol>`;
  for(const l of st.lessons){
   if(!l.url){h+=`<li class="soon"><span class="n">${l.n}</span><span>${l.title}</span></li>`;continue}
   const done=d.quiz&&d.quiz[l.slug];
   h+=`<li><a href="${root.href+l.url}"${l.url===here?' aria-current="page"':''}><span class="n">${l.n}</span><span>${l.title}</span>${done?'<i class="ok" title="Quiz done"></i>':''}</a></li>`;
   for(const p of l.papers)h+=`<li><a href="${root.href+p.url}"${p.url===here?' aria-current="page"':''}><span class="n">·</span><span>Paper: ${p.title}</span></a></li>`}
  if(st.project)h+=`<li class="proj"><a href="${root.href+st.project.url}"${st.project.url===here?' aria-current="page"':''}><span class="n">✦</span><span>Project: ${st.project.title}</span></a></li>`;
  h+='</ol></details>'}
 nav.innerHTML=h;document.querySelector('.am-top').after(nav);
 const show=document.createElement('button');show.type='button';show.className='am-sideshow';show.setAttribute('aria-controls','am-side');show.setAttribute('aria-expanded','false');show.title='Show the course panel (press [ )';
 show.innerHTML='<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3.5 5h13M3.5 10h13M3.5 15h13" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg><span>Course</span>';
 nav.after(show);
 const hide=nav.querySelector('.am-sidehide');
 const set=(off,focus)=>{doc.classList.toggle('side-off',off);try{localStorage.setItem('am.side',off?'off':'on')}catch(e){}
  hide.setAttribute('aria-expanded',String(!off));show.setAttribute('aria-expanded',String(!off));
  hide.setAttribute('aria-label','Hide the course panel');show.setAttribute('aria-label','Show the course panel');
  if(focus)(off?show:hide).focus()};
 set(doc.classList.contains('side-off'),false);
 hide.addEventListener('click',()=>set(true,true));show.addEventListener('click',()=>set(false,true));
 document.addEventListener('keydown',e=>{const tag=(e.target.tagName||'').toLowerCase();if(e.key!=='['||e.ctrlKey||e.metaKey||e.altKey||tag==='input'||tag==='textarea'||tag==='select'||e.target.isContentEditable||!matchMedia('(min-width:1200px)').matches)return;
  e.preventDefault();set(!doc.classList.contains('side-off'),true)});
 const cur=nav.querySelector('[aria-current]');if(cur&&!doc.classList.contains('side-off')){const r=cur.getBoundingClientRect();nav.scrollTop+=r.top-nav.getBoundingClientRect().top-nav.clientHeight/2}
}
function rise(){
 if(!('IntersectionObserver' in window)||matchMedia('(prefers-reduced-motion: reduce)').matches)return;
 const els=document.querySelectorAll('.fig2,.fig,.quiz,.stepper,.am-route,.keybox,.cards>div,.stage,.how3 li,.am-pager a,.res');
 const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in');io.unobserve(e.target)}}),{rootMargin:'0px 0px -8% 0px'});
 els.forEach(el=>{const r=el.getBoundingClientRect();if(r.top<innerHeight)return;el.classList.add('am-rise');io.observe(el)});
}

const go=()=>{tools();menu();folds();lesson();home();offline();sidebar();rise()};
document.readyState==='loading'?document.addEventListener('DOMContentLoaded',go):go();
}
