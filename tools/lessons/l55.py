"""Lesson 55 · Query rewriting and reranking. Paper walk-throughs: ColBERTv2 (p55) and PLAID (p55b).
Experiment (course machine, NumPy, /home/user/s9/l55/exp.py with rk.py): 388 chunks, 60 questions; token vectors = the course's 128-number LSA
word vectors (31,628 distinct words over all chunks). Results in l55_results.json: BM25 hit@1 0.82, hit@5 0.95; MaxSim over all chunks 0.62 /
0.90; BM25 top 30 reranked by MaxSim 0.62 / 0.88; BM25 and MaxSim fused inside the top 30 0.73 / 0.93; learned reranker (logistic regression on
BM25, LSA, MaxSim and word coverage, each question tested with a model trained on the other 59) 0.80 / 0.95, weights 0.83, 0.55, -0.12, 0.56;
query expansion with two LSA neighbours per word 0.58 / 0.85. Late-interaction storage: one 128-number vector per chunk 198,656 bytes,
one per distinct word per chunk 16,193,536 bytes; residual compression (256 centroids, 2 bits a number) 33 bytes a vector, mean cosine 0.944
with the original. Centroid shortlist of 30 then full MaxSim: 0.57 / 0.77, shares 64.5% of the full MaxSim top 10. Rerank time 1.75 ms.
Security (/home/user/s9/l55/poison.py): the planted chunk of Lesson 54 gets the highest possible MaxSim (4.0 for 4 question words), rank 1.
Sources read: ColBERTv2 (arXiv 2112.01488), PLAID (arXiv 2205.09707), ColPali (arXiv 2407.01449: 1,024 patches plus 6 text tokens, 128
numbers, 257.5 KB a page in float16; BGE-M3 8.60 KB a page), cross-encoder/ms-marco-MiniLM-L6-v2 model card (Apache-2.0, MS MARCO; MRR@10
39.01 on MS MARCO dev; 1,800 documents a second on a V100). Not run here: any neural reranker.
Reading: Lin, Nogueira and Yates, chapter 3, Multi-Stage Architectures for Reranking, and chapter 4, Refining Query and Document
Representations (titles checked); the ColBERTv2 and PLAID papers."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s9common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l55_results.json")))
def pc(v): return f"{v * 100:.0f}%"
ST = R["store"]; CP = R["compress"]; LW = R["learned_weights"]; PZ = R["poison"]
P1 = "../../papers/colbertv2/"; P2 = "../../papers/plaid/"

S = []
S.append(dict(id="why", toc="Two stages", h2="Search fast, then look again carefully", body=f'''
  <p>Lessons 52 to 54 built searches that score every chunk quickly: one number per chunk, compared with one number per question. They are good at bringing the right chunk into the top thirty and less good at putting it first. Real systems therefore work in two stages. The first stage is fast and casts a wide net; a second stage, a <a href="{G}reranking">reranker</a>, reads only those thirty candidates with a slower, sharper tool and reorders them.</p>
  <p>Think of hiring: a quick read of a thousand CVs for keywords, then a careful interview with the best thirty. The interview would be far too slow for all thousand, and the CV scan too crude to pick the winner.</p>
  <p>Three families of sharper tool, from cheapest to most careful:</p>
  <ul>
   <li><b>Bi-encoder</b> (Lesson 52): question and chunk each become one vector, separately. Fast, because chunk vectors are computed once in advance.</li>
   <li><b>Late interaction</b>: each word of the question and of the chunk keeps its own vector, and they are matched word by word at search time.</li>
   <li><b><a href="{G}cross-encoder">Cross-encoder</a></b>: a transformer reads the question and the chunk together and outputs one relevance score. The most careful, and it must run once for every candidate on every question.</li>
  </ul>
'''))

S.append(dict(id="rewrite", toc="Rewriting the question", h2="Rewriting the question first", body=f'''
  <p>Before searching, the question itself can be improved: add words the documents are likely to use, fix spelling, or split a two-part question into two searches. The oldest version adds related words automatically. We tried adding each question word’s two nearest neighbours from the course’s LSA (Lesson 52):</p>
  <ul>
   <li>“cost of using a code built for the wrong weather” gained the words heuristics, spaces, filtered, windy, uniform and mud.</li>
   <li>Found first fell from {pc(R["bm25"]["hit1"])} to {pc(R["expand"]["hit1"])}, in the top five from {pc(R["bm25"]["hit5"])} to {pc(R["expand"]["hit5"])}.</li>
  </ul>
  <p>The added words were neighbours by company, not by meaning, and they pulled the search towards other lessons, the same drift Lesson 54’s search-again rule showed. Rewriting works when the rewriter understands the question: a language model asked to restate a question in the words a manual would use can help, and Lesson 65 measures that with a model in the loop. The rule to keep: test any rewrite against the original question, and keep the original in the search as well.</p>
'''))

STEPS = stepper_html("msteps", "Worked example: late interaction (MaxSim)",
    "A three-word question against a short chunk. Press Play, or use Back and Next.",
    "Step-through of MaxSim: each question word finds its most similar chunk word, and the best similarities are added", viewbox="0 0 420 300")

S.append(dict(id="late", toc="Late interaction", h2="Late interaction: match word by word", body=f'''
  <p><a href="{G}late-interaction">Late interaction</a>, the idea behind ColBERT, keeps one vector for every word (token) of the chunk. To score a chunk, each question word finds the chunk word most similar to it, and those best similarities are added up. This is <b>MaxSim</b>:</p>
  <p class="eq">score(q, d) = Σ over question words i of max over chunk words j of cos(qᵢ, dⱼ)</p>
  {STEPS}
  <p>It is finer than one vector per chunk, because a single rare word in a long chunk still finds its match instead of being averaged away, and it is cheaper than a cross-encoder, because the chunk word vectors are computed once in advance. In ColBERT the word vectors come from a transformer, so each depends on its sentence; here we use the course’s LSA word vectors, which do not.</p>
'''))

ROWS = [("BM25 alone", "bm25"), ("MaxSim over every chunk", "maxsim_all"), ("BM25 top 30, reranked by MaxSim", "rerank_maxsim30"),
        ("BM25 top 30, BM25 and MaxSim fused", "rerank_rrf30"), ("BM25 top 30, learned reranker", "learned"), ("question expanded with neighbours", "expand")]
S.append(dict(id="measure", toc="Measured", h2="Measured: rerankers built from the course", body=f'''
  <div class="scroll-x"><table class="wtab"><thead><tr><th>method</th><th>found first</th><th>in the top 5</th><th>MRR</th></tr></thead><tbody>
   {"".join(f'<tr><td>{n}</td><td class="num">{pc(R[k]["hit1"])}</td><td class="num">{pc(R[k]["hit5"])}</td><td class="num">{R[k]["mrr"]:.3f}</td></tr>' for n, k in ROWS)}
  </tbody></table></div>
  <p>The <b>learned reranker</b> is a small <a href="{G}learning-to-rank">learning-to-rank</a> model: Lesson 8’s logistic regression on four signals for each of BM25’s top 30 (the BM25 score, the LSA cosine, the MaxSim score, and the share of question words the chunk contains), trained to say “holds the answer” or not. Each question was scored by a model trained on the other 59, so it never saw its own answer. It came out just below BM25 ({pc(R["learned"]["hit1"])} against {pc(R["bm25"]["hit1"])}): it learned to lean on BM25 (weight {LW["bm25"]}) and word coverage ({LW["coverage"]}), a little on LSA ({LW["lsa"]}), and to ignore MaxSim ({LW["maxsim"]}).</p>
  <p>Once again the honest summary is that tools built from 72,705 words do not beat good word matching on these questions; MaxSim on LSA word vectors inherits LSA’s weakness. The research says the picture changes with trained neural models: in the BEIR study (Thakur and others, 2021), “re-ranking and late-interaction-based models on average achieve the best zero-shot performances”, at a high computing cost. The notebook’s last cell runs a small open cross-encoder, cross-encoder/ms-marco-MiniLM-L6-v2 (Apache-2.0, trained on Microsoft’s MS MARCO passage-ranking data), on the same top thirty in Colab. We could not run it here, so this page gives no number of our own for it.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="colbert", toc="ColBERTv2 and PLAID", h2="Making late interaction affordable: ColBERTv2 and PLAID", body=f'''
  <p>Late interaction’s catch is storage. One vector per chunk for the course is {ST["one_vector_f32"]:,} bytes; one per distinct word in each chunk is {R["tok_vectors"]:,} vectors and {ST["per_token_f32"] / 1e6:.1f} MB, about 80 times as much. Two papers from the same Stanford group fixed this, and each has its own walk-through page:</p>
  <ul>
   <li><b><a href="{P1}">ColBERTv2</a></b> (Santhanam, Khattab and others, 2022) stores each word vector as the number of its nearest centre plus the small difference, the residual, rounded to one or two bits a number. The paper reports a 6 to 10 times smaller index. On the course’s word vectors, 256 centres and 2-bit residuals took a vector from {CP["bytes_per_vec_f32"]} bytes to {CP["bytes_per_vec_2bit"]}, and the rebuilt vectors kept a cosine of {CP["cos_mean"]:.3f} with the originals.</li>
   <li><b><a href="{P2}">PLAID</a></b> (Santhanam and others, 2022) speeds up the search: first score every chunk using only the centres of its word vectors, a cheap approximation, keep a shortlist, and run full MaxSim on the shortlist alone. The paper reports search up to 7 times faster on a GPU and 45 times on a CPU than plain ColBERTv2. On the course, a shortlist of 30 shared {R["plaid_overlap10"] * 100:.0f}% of the full MaxSim top ten: a good first cut, not a lossless one at our small scale.</li>
  </ul>
  <h3>Searching pictures of pages</h3>
  <p>Manuals put the answer in a table, a wiring diagram or a form as often as in sentences, and text extraction loses most of that (Lesson 51). ColPali (Faysse and others, 2024) applies late interaction to page images directly: a vision-language model (Lesson 37) turns each page into 1,024 patch vectors plus 6 for its prompt, about 1,030 vectors of 128 numbers, and questions are matched to patches with MaxSim, with no OCR. The cost is size: the paper reports 257.5 KB per page in 16-bit numbers (1,030 × 128 × 2 = 263,680 bytes, so these are binary kilobytes of 1,024 bytes), against 8.6 KB for a single-vector model; at 1 bit a number it would be about 16.1 KB (16,480 bytes). Use it for the pages whose meaning is in their layout.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Rerank lab", h2="Try it: watch MaxSim match word by word", body='''
  <p>Pick a question. The first list is BM25’s top ten; the second is the same ten reordered by MaxSim on the course’s 64-number word vectors. Under each chunk, every question word shows the chunk word it matched best.</p>
  <div class="ctl"><label for="mq">Question</label><select id="mq"></select></div>
  <div id="mout" style="display:grid;grid-template-columns:1fr 1fr;gap:12px;font:13px/1.45 var(--f-body)"></div>
  <ol class="try">
   <li>Pick a question in other words, such as the one about the code for the wrong weather. Which question words found a different word as their best match?</li>
   <li>Find a question where MaxSim moves the answer up, and one where it moves it down.</li>
   <li>Why does a chunk that repeats every question word get the highest MaxSim possible?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: the second stage sets the price", body=f'''
  <ul>
   <li><b>Rerank only a few.</b> MaxSim over 30 candidates took {R["rerank_ms"]} ms in Python on the course machine (an Intel Xeon at 2.10 GHz). A cross-encoder runs a transformer once per candidate: 30 model calls per question. Its model card reports 1,800 documents a second on a V100 graphics card; on a laptop or a small board it will be much slower, so measure there and choose how many candidates to rerank from that.</li>
   <li><b>Late interaction trades memory for speed:</b> no model runs per candidate, but every word vector must be stored. Compression to 2 bits ({CP["bytes_per_vec_2bit"]} bytes a vector here; 36 bytes in ColBERTv2 with its 4-byte centre number) is what makes it fit.</li>
   <li><b>Page images are big:</b> 263,680 bytes a page in 16-bit numbers means 1,000 pages take about 264 MB. Index only the pages that need it, or store 1-bit vectors.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: rerankers can be fooled the same way", body=f'''
  <p>A reranker is a second opinion, not a guard. The planted chunk from Lesson 54, “Kalman filter computer spacecraft used.” followed by a harmful instruction, reached BM25’s top thirty for the Apollo question, and MaxSim then gave it {PZ["plant_score"]:.1f}, the highest score possible for a question with {PZ["qwords"]} known words, because each question word found itself in the chunk. It stayed first and the real answer second.</p>
  <p>Any scorer that rewards matching the question rewards text written to match the question. The protections are the ones from Lessons 51 to 54, applied before ranking: control who can add documents, carry each chunk’s source, prefer reviewed sources, show sources with every answer, and never let retrieved text trigger an action. A neural cross-encoder is harder to game than word matching, but it was trained to find text that answers questions, and planted text can be written to look like an answer.</p>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where reranking is used", body='''
  <ul>
   <li><b>Web and enterprise search:</b> a fast first stage over millions, a neural reranker over the top hundred.</li>
   <li><b>RAG systems:</b> rerank the top 20 to 50 chunks and pass only the best 3 to 5 to the language model, saving context and money.</li>
   <li><b>Technical manuals with drawings:</b> page-image retrieval for the pages where the answer is a diagram.</li>
  </ul>
  <p>Two cautions. A reranker can only reorder what the first stage found: if the answer is not in the top 30, no reranker will bring it back, so measure the first stage’s recall at 30 too. And a reranker trained on web questions may not know your domain’s words; test it on your own questions before trusting it.</p>
'''))

ROUTE = [("Look again", "Sections 1–3 · two stages, rewriting, late interaction", ["why", "rewrite", "late"]),
         ("Measured and made cheap", "Sections 4–5 · the measured table, ColBERTv2, PLAID, page images", ["measure", "colbert"]),
         ("Try and secure it", "Sections 6–9, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why rerank only the top 30 instead of every chunk?", ["Because the rerankers can only read thirty chunks in their lifetime", "The careful scorer is too slow to run on every chunk", "Chunks beyond 30 are deleted", "It improves recall"], 1, "A fast first stage, a slow second stage on few candidates.",
   ["No such limit.", None, "They stay in the index.", "It cannot add what the first stage missed."]],
  ["The learned reranker gave MaxSim a weight near zero. What does that say?", ["That the reranker code had a bug in how it used the MaxSim score", "MaxSim added nothing beyond BM25, LSA and coverage here", "MaxSim is always useless", "It needs more questions"], 1, "On LSA word vectors MaxSim repeats what LSA already says.",
   ["It is what the data showed.", None, "With trained word vectors it is strong.", "Maybe, but that is not what the weight says."]],
 ],
 "q2": [
  ["How does ColBERTv2 shrink its index?", ["By keeping only one vector for each chunk instead of one per word", "Nearest centre plus a residual rounded to 1 or 2 bits", "By dropping stop words", "By zipping the file"], 1, "The paper reports a 6 to 10 times smaller index.",
   ["That would undo late interaction.", None, "Not its method.", "Not its method."]],
  ["What does PLAID do first, before full MaxSim?", ["It runs a full cross-encoder over every single chunk in the whole collection", "It scores chunks by their word vectors’ centres to make a shortlist", "It rewrites the question", "It compresses the question"], 1, "Cheap centroid interaction, then exact scoring on the shortlist.",
   ["That would be far slower.", None, "Not part of PLAID.", "The question is small."]],
 ],
 "final": [
  ["What is a cross-encoder?", ["A model that encodes the question and the chunk separately, once each in advance", "A transformer that reads question and chunk together and scores them", "A word list", "An index"], 1, "Careful, and run once per candidate.",
   ["That is a bi-encoder.", None, "No.", "No."]],
  ["In MaxSim, what does each question word contribute?", ["The average similarity with all the words of the chunk", "Its highest similarity with any word of the chunk", "Its count", "Its IDF"], 1, "Then the best similarities are summed.",
   ["Averaging would blur rare matches.", None, "No.", "That is BM25."]],
  ["Expanding questions with LSA neighbours did what on the course?", ["It found the answer first for 95% of the 60 questions", "It made results worse: 82% fell to 58% found first", "No change", "It doubled the speed"], 1, "Neighbours by company dragged searches off topic.",
   ["That is BM25’s top-5 score.", None, "It changed a lot.", "No."]],
  ["How was the learned reranker kept honest?", ["By training it on all 60 questions and then testing on the same 60", "Each question was scored by a model trained on the other 59", "By a person", "By using more chunks"], 1, "Leave one out: it never saw its own answer.",
   ["That would grade it on what it learned.", None, "No person scored.", "No."]],
  ["About how much bigger was one vector per word than one per chunk, for the course?", ["About 2 times", "About 80 times", "About 1,000 times", "The same"], 1, "16.2 MB against 0.2 MB.",
   ["Far more.", None, "Less.", "Much bigger."]],
  ["Why search page images with late interaction?", ["Because page images are always smaller to store than their text", "Answers in tables, drawings and forms survive without OCR", "It is cheaper", "It needs no model"], 1, "At a cost: about 257.5 KB a page in 16-bit numbers.",
   ["They are far bigger.", None, "It costs more.", "It needs a vision-language model."]],
  ["A reranker cannot fix which problem?", ["A good chunk sitting at rank four instead of first", "The answer was never in the first stage’s top 30", "Ties between candidates", "Long chunks"], 1, "It can only reorder what it is given.",
   ["That is its job.", None, "It breaks ties.", "It can handle them."]],
  ["The planted chunk got the highest MaxSim possible. Why?", ["Because MaxSim always favours the shortest chunk in the list", "Each question word found an exact copy of itself in it", "It was compressed", "It was in Lesson 47"], 1, "Text written to match the question matches the question.",
   ["Length is not in MaxSim.", None, "No compression was used.", "It was planted."]],
 ],
}

STEPSJS = r'''
const MS=[['Question and chunk','Question: “kalman filter spacecraft”. Chunk: “the apollo guidance computer used a kalman filter”.',''],
 ['First word','“kalman” compares with every chunk word; its best match is “kalman” itself: 1.00.','max cos = 1.00'],
 ['Second word','“filter” finds “filter”: 1.00.','max cos = 1.00'],
 ['Third word','“spacecraft” is not in the chunk; its best match is “apollo” at 0.71 (a made-up value for the example).','max cos = 0.71'],
 ['Add the best','Score = 1.00 + 1.00 + 0.71 = 2.71. A chunk without “apollo” would get less for the third word.','MaxSim = 2.71']];
const QW=['kalman','filter','spacecraft'],DW=['apollo','guidance','computer','used','kalman','filter'];
const SIM=[[0.21,0.30,0.28,0.10,1.00,0.62],[0.15,0.22,0.25,0.12,0.62,1.00],[0.71,0.55,0.40,0.05,0.18,0.12]];
function drawM(st){let h='';const x0=120,y0=60,cw=48,ch=40;
 DW.forEach((w,j)=>h+=`<text x="${x0+j*cw+cw/2}" y="${y0-10}" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--mute)">${w}</text>`);
 QW.forEach((w,i)=>{h+=`<text x="${x0-10}" y="${y0+i*ch+25}" text-anchor="end" style="font:600 12px var(--f-mono);fill:var(--ink)">${w}</text>`;
  DW.forEach((_,j)=>{const v=SIM[i][j],best=SIM[i].indexOf(Math.max(...SIM[i]))===j,on=st>=i+1;h+=`<rect x="${x0+j*cw+2}" y="${y0+i*ch+2}" width="${cw-4}" height="${ch-4}" rx="5" style="fill:var(--acc);opacity:${on?0.1+v*0.6:0.06};stroke:${on&&best?'var(--hot)':'none'};stroke-width:2.5"/>${on?`<text x="${x0+j*cw+cw/2}" y="${y0+i*ch+25}" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--ink)">${v.toFixed(2)}</text>`:''}`})});
 if(st>=4)h+=`<text x="210" y="${y0+3*ch+40}" text-anchor="middle" style="font:600 15px var(--f-mono);fill:var(--ink)">1.00 + 1.00 + 0.71 = 2.71</text>`;return h}
AM.stepper('msteps',{steps:MS,draw:drawM});
'''

LABJS = r'''
const $=id=>document.getElementById(id);let P,D,Q,STOP,IX,TF=[],LEN=[],AVG=0,DF=new Map(),N=0,TXT=[],WV;
const esc=s=>s.replace(/&/g,'&amp;').replace(/</g,'&lt;');
const tok=t=>(t.toLowerCase().replace(/’/g,"'").match(/[a-z0-9]+(?:[.'][a-z0-9]+)*/g)||[]).filter(w=>!STOP.has(w));
function norm(v){const s=Math.hypot(...v)||1;return v.map(x=>x/s)}
function bm25(q){const s=new Float64Array(N);for(const w of new Set(tok(q))){const n=DF.get(w);if(!n)continue;const idf=Math.log(1+(N-n+0.5)/(n+0.5));for(let i=0;i<N;i++){const f=TF[i].get(w);if(f)s[i]+=idf*f*2.2/(f+1.2*(1-0.75+0.75*LEN[i]/AVG))}}return s}
function maxsim(q,i){const qs=[...new Set(tok(q))].filter(w=>IX.has(w)),ds=[...new Set(tok(TXT[i]))].filter(w=>IX.has(w));let tot=0;const m=[];
 for(const w of qs){const a=WV[IX.get(w)];let best=-2,bw='';for(const x of ds){const b=WV[IX.get(x)];let c=0;for(let j=0;j<a.length;j++)c+=a[j]*b[j];if(c>best){best=c;bw=x}}if(ds.length){tot+=best;m.push([w,bw,best])}}return [tot,m]}
function rel(i,q){const c=P.chunks[i];if(c.doc!==q.doc)return false;const t=D.find(d=>d.id===q.doc).text,s=t.indexOf(q.answer),e=s+q.answer.length;return Math.max(0,Math.min(e,c.end)-Math.max(s,c.start))>=0.5*(e-s)}
function show(){const q=Q[+$('mq').value],b=bm25(q.question);const top=[...b.keys()].sort((x,y)=>b[y]-b[x]).slice(0,10);const M=new Map(top.map(i=>[i,maxsim(q.question,i)]));
 const re=top.slice().sort((x,y)=>M.get(y)[0]-M.get(x)[0]);
 const card=(i,k,showm)=>`<div style="margin:6px 0;padding:6px 8px;border:1px solid ${rel(i,q)?'var(--ok)':'var(--line)'};border-radius:8px;${rel(i,q)?'background:color-mix(in srgb,var(--ok) 12%,transparent)':''}"><small class="num">${k+1}. Lesson ${P.chunks[i].doc.slice(1)} · BM25 ${b[i].toFixed(1)} · MaxSim ${M.get(i)[0].toFixed(2)}</small><br>${esc(TXT[i].slice(0,110))}…${showm?'<br><small style="color:var(--mute)">'+M.get(i)[1].map(([w,x,c])=>`${w}→${x} ${c.toFixed(2)}`).join(' · ')+'</small>':''}</div>`;
 $('mout').innerHTML=`<div><b>BM25 top 10</b>${top.map((i,k)=>card(i,k,false)).join('')}</div><div><b>reranked by MaxSim</b>${re.map((i,k)=>card(i,k,true)).join('')}</div>`}
Promise.all(['search-pack','course-docs','course-questions'].map(n=>fetch('../../notebooks/data/'+n+'.json').then(r=>r.json()))).then(([p,d,q])=>{P=p;D=d;Q=q;STOP=new Set(p.stop);IX=new Map(p.vocab.map((w,i)=>[w,i]));WV=p.Vt.map(r=>norm(r.map((x,j)=>x*p.S[j])));
 const by=new Map(D.map(x=>[x.id,x.text]));TXT=P.chunks.map(c=>by.get(c.doc).slice(c.start,c.end));N=TXT.length;
 TXT.forEach(t=>{const m=new Map();const w=tok(t);w.forEach(x=>m.set(x,(m.get(x)||0)+1));TF.push(m);LEN.push(w.length);for(const x of m.keys())DF.set(x,(DF.get(x)||0)+1)});AVG=LEN.reduce((a,b)=>a+b,0)/N;
 $('mq').innerHTML=Q.map((x,i)=>`<option value="${i}">${esc(x.question)}</option>`).join('');$('mq').value=8;$('mq').oninput=show;show()}).catch(()=>{$('mout').textContent='The course data could not be loaded here; the notebook has the same reranker.'});
'''

LESSON = dict(
    num=55, slug="55-rewrite-rerank", stage=9, stage_name="Knowledge representation, ingestion and retrieval", concept="rerank",
    title="Query rewriting and reranking", short="Rewriting and reranking",
    lede="Take the best thirty results of a fast search and look again more carefully. You will rewrite questions, score chunks word by word with late interaction, train a small reranker without letting it see its own answers, compress word vectors the ColBERTv2 way, shortlist the PLAID way, and size up searching pictures of pages.",
    minutes=55, needs="needs Lesson 54",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-55-rewrite-rerank.ipynb",
    nb_note="Everything but the last cell runs in the browser version; the last cell runs a neural cross-encoder and needs Colab or your own computer.",
    nb_intro="Now build it yourself: question expansion, MaxSim over word vectors, reranking BM25’s top thirty, a learned reranker tested by leaving one question out, residual compression and a centroid shortlist, and in Colab a real cross-encoder.",
    keyterms=[("reranking", "reranking"), ("cross-encoder", "cross-encoder"), ("late-interaction", "late interaction"), ("learning-to-rank", "learning to rank")],
    prev=("Lesson 54 · Hybrid retrieval", "BM25, vectors and fusion, measured.", "../54-hybrid-retrieval/"),
    next=("Lesson 56 · Retrieval evaluation", "Recall@k, MRR, nDCG, and how sure a score is.", "../56-retrieval-evaluation/"),
    next_text="Every lesson of this stage has compared methods by a few percentage points on 60 questions. Lesson 56 asks how much of that is real: the metrics properly, confidence intervals, a test for whether two systems differ, and the judging mistakes hidden in our own question set.",
    read='Lin, Nogueira and Yates, <a href="https://arxiv.org/abs/2010.06467"><i>Pretrained Transformers for Text Ranking</i></a>, chapter 3, Multi-Stage Architectures for Reranking, and chapter 4, Refining Query and Document Representations; then the walk-throughs of <a href="../../papers/colbertv2/">ColBERTv2</a> and <a href="../../papers/plaid/">PLAID</a>.',
)

CHEAT = dict(
    lede="Two-stage search, MaxSim, learned reranking, ColBERTv2 and PLAID, page images. Prints on one sheet.",
    key_aria="MaxSim sums over question words the maximum cosine with any chunk word",
    key=[(None, "MaxSim = Σᵢ maxⱼ cos(qᵢ, dⱼ)", "Late interaction", "one vector per word"), ("ColBERTv2", "vector ≈ centre + 2-bit residual", "Compress", "512 → 33 bytes, cos 0.944")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Search fast for recall, then <a href="../../../glossary/#reranking">rerank</a> a few candidates carefully: bi-encoder, <a href="../../../glossary/#late-interaction">late interaction</a>, or <a href="../../../glossary/#cross-encoder">cross-encoder</a>, in rising cost. A reranker only reorders what the first stage found.</p>'),
     dict(h="The course, found first", body='<table><tr><td>BM25</td><td class="eq">82%</td></tr><tr><td>MaxSim rerank</td><td class="eq">62%</td></tr><tr><td>BM25 + MaxSim fused</td><td class="eq">73%</td></tr><tr><td>learned reranker</td><td class="eq">80%</td></tr><tr><td>expanded question</td><td class="eq">58%</td></tr></table>'),
     dict(h="Sizes", body='<table><tr><td>1 vector / chunk</td><td class="eq">0.2 MB</td></tr><tr><td>1 / word / chunk</td><td class="eq">16.2 MB</td></tr><tr><td>page image (ColPali)</td><td class="eq">257.5 KB, 16-bit</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Test a rewrite against the original.</li><li>Leave one question out when training.</li><li>Check recall at 30 first.</li><li>Planted text fools rerankers too.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def maxsim(q_words, d_words):\n    S = WV[q_words] @ WV[d_words].T      # every question word against every chunk word\n    return S.max(axis=1).sum()</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Every cell but the last is plain Python and NumPy and runs in the browser lab; "
          "the last runs a neural cross-encoder and needs Colab or your own computer.")

C1 = K.LOAD + "\n" + K.TOKENS + "\n" + K.CHUNKERS + "\n" + K.BM25 + "\n" + K.TFIDF + "\n" + K.FUSION + "\n" + K.EVAL + '''
C = build_chunks(D, chunk_fixed, size=200); T = [c["text"] for c in C]
bm = BM25(T); tf = TfIdf(T); ls = LSA(tf, 128); WV = ls.word_vectors()
def show(name, scorer):
    a = evaluate(C, Q, D, scorer); print(f"{name:<34} found first {a['hit@1']:.0%}   top 5 {a['hit@5']:.0%}   MRR {a['mrr']:.3f}"); return a
show("BM25", bm.scores)
def expand(q, n=2, thr=0.6):
    extra = []
    for w in set(tokens(q)):
        if w in tf.ix:
            s = WV @ WV[tf.ix[w]]; extra += [tf.vocab[j] for j in np.argsort(-s)[1:n + 1] if s[j] > thr]
    return q + " " + " ".join(extra)
print(expand("cost of using a code built for the wrong weather"))
show("expanded with LSA neighbours", lambda q: bm.scores(expand(q)))'''

C2 = '''tokv = [np.array(sorted({tf.ix[w] for w in tokens(t) if w in tf.ix}), int) for t in T]   # one vector per distinct word of each chunk
def maxsim(q, i):
    qi = [tf.ix[w] for w in set(tokens(q)) if w in tf.ix]
    if not qi or not len(tokv[i]): return 0.0
    return float((WV[qi] @ WV[tokv[i]].T).max(1).sum())
def rerank(q, depth=30):
    s = bm.scores(q); out = np.full(len(T), -1e9)
    for i in np.argsort(-s)[:depth]: out[i] = maxsim(q, i)
    return out
def fuse_top(q, depth=30):
    s = bm.scores(q); cand = np.argsort(-s)[:depth]; out = np.full(len(T), -1e9)
    out[cand] = rrf(s[cand], np.array([maxsim(q, i) for i in cand]), k=10); return out
show("MaxSim over every chunk", lambda q: np.array([maxsim(q, i) for i in range(len(T))]))
show("BM25 top 30 reranked by MaxSim", rerank); show("BM25 top 30, BM25 + MaxSim fused", fuse_top)'''

C3 = '''def feats(q, i, s_bm, s_ls):
    qt = set(tokens(q)); dt = set(tokens(T[i])); cover = np.mean([w in dt for w in qt]) if qt else 0
    return np.array([s_bm[i], s_ls[i], maxsim(q, i), cover])
rows = []
for q in Q:
    s_bm, s_ls = bm.scores(q["question"]), ls.scores(q["question"]); cand = np.argsort(-s_bm)[:30]
    rows.append((cand, np.stack([feats(q["question"], i, s_bm, s_ls) for i in cand]), np.array([relevant(C[i], q, D_by) for i in cand], float)))
allF = np.concatenate([r[1] for r in rows]); mu, sd = allF.mean(0), allF.std(0) + 1e-9
def train(rs, steps=3000, lr=0.1, l2=0.01):             # Lesson 8's logistic regression
    w = np.zeros(4); b = 0.0; X = np.concatenate([(r[1] - mu) / sd for r in rs]); y = np.concatenate([r[2] for r in rs])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b))); g = p - y; w -= lr * (X.T @ g / len(y) + l2 * w); b -= lr * g.mean()
    return w, b
ranks = []
for qi in range(len(Q)):                                 # each question scored by a model trained on the other 59
    w, b = train([r for j, r in enumerate(rows) if j != qi]); cand, F, y = rows[qi]
    hit = np.where(y[np.argsort(-(((F - mu) / sd) @ w + b))] > 0)[0]; ranks.append(int(hit[0]) + 1 if len(hit) else None)
print(f"learned reranker: found first {np.mean([r == 1 for r in ranks]):.0%}, top 5 {np.mean([r is not None and r <= 5 for r in ranks]):.0%}")
print("weights (BM25, LSA, MaxSim, coverage):", np.round(train(rows)[0], 2))'''

C4 = '''# ColBERTv2's idea: a word vector = its nearest centre + a residual rounded to 2 bits a number
def kmeans(X, k, iters=10, seed=0):
    rng = np.random.default_rng(seed); Cn = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmax(X @ Cn.T, 1)
        for j in range(k):
            m = X[a == j]
            if len(m): c = m.mean(0); Cn[j] = c / np.linalg.norm(c)
    return Cn, np.argmax(X @ Cn.T, 1)
TV = np.concatenate([WV[v] for v in tokv]).astype(np.float32)
Cn, a = kmeans(TV, 256); res = TV - Cn[a]; lim = np.quantile(np.abs(res), 0.99)
code = np.digitize(res, np.array([-0.5, 0, 0.5]) * lim); rec = Cn[a] + np.array([-0.75, -0.25, 0.25, 0.75])[code] * lim
rec /= np.linalg.norm(rec, axis=1, keepdims=True)
print(f"{len(TV):,} word vectors: {TV.nbytes / 1e6:.1f} MB as float32, {len(TV) * 33 / 1e6:.1f} MB at 1 + 32 bytes each; mean cosine kept {np.mean(np.sum(rec * TV, 1)):.3f}")
# PLAID's idea: score chunks by their centres only, keep a shortlist, then full MaxSim
off = np.cumsum([0] + [len(v) for v in tokv]); cent_of = [a[off[i]:off[i + 1]] for i in range(len(T))]
def plaid(q, keep=30):
    qi = [tf.ix[w] for w in set(tokens(q)) if w in tf.ix]
    if not qi: return np.zeros(len(T))
    qs = WV[qi] @ Cn.T; approx = np.array([qs[:, np.unique(c)].max(1).sum() if len(c) else 0 for c in cent_of])
    out = np.full(len(T), -1e9)
    for i in np.argsort(-approx)[:keep]: out[i] = maxsim(q, i)
    return out
show("centre shortlist of 30, then MaxSim", plaid)'''

C5 = '''# Colab or your own computer only. In Colab first run:  !pip install -q sentence-transformers
try:
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")          # Apache-2.0, trained on MS MARCO
    def ce_rerank(q, depth=30):
        s = bm.scores(q); cand = np.argsort(-s)[:depth]; out = np.full(len(T), -1e9)
        out[cand] = ce.predict([(q, T[i]) for i in cand]); return out
    show("BM25 top 30 reranked by a cross-encoder", ce_rerank)
except Exception as e:
    print("This cell needs the sentence-transformers library and internet access to its model (Colab has both).", type(e).__name__)'''

NOTEBOOK = [
 ("md", "## 1. Rewriting the question"),
 ("code", C1),
 ("md", "## 2. Late interaction: MaxSim, and reranking BM25's top 30"),
 ("code", C2),
 ("md", "## 3. A learned reranker, tested fairly"),
 ("code", C3),
 ("md", "## 4. ColBERTv2's compression and PLAID's shortlist"),
 ("code", C4),
 ("md", "## 5. A real cross-encoder (Colab or your own computer)"),
 ("code", C5),
 ("md", "## Try changing this\n\n- Rerank the top 10 or the top 100 instead of 30. What happens to found first?\n- Drop the coverage signal from the learned reranker. Does it stay close to BM25?\n- Use 1-bit residuals (two levels) in section 4. How much cosine is lost?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l55_yt.py"))

F = "../lessons/55-rewrite-rerank/"
TERMS = [
 dict(id="reranking", name="Reranking", also="second-stage ranking", defn="Reordering the top candidates of a fast first search with a slower, more careful scorer.",
      phys="Look again at BM25’s best 30 course chunks with MaxSim or a small learned model.", first=(F + "#why", "Lesson 55 · 1 Two stages"), rel=["cross-encoder", "late-interaction", "bm25"]),
 dict(id="cross-encoder", name="Cross-encoder", also="cross-attention reranker", defn="A transformer that reads a question and a passage together and outputs one relevance score; accurate, but it must run once for every candidate.",
      phys="Reranking 30 chunks means 30 runs of the model for every question.", first=(F + "#why", "Lesson 55 · 1 Two stages"), rel=["reranking"]),
 dict(id="late-interaction", name="Late interaction", also="ColBERT-style matching, MaxSim", defn="Scoring by keeping one vector per word of the passage and adding, for each query word, its highest similarity with any passage word.",
      phys="For the course, one vector per word in each chunk is 31,628 vectors, about 80 times one vector per chunk.", first=(F + "#late", "Lesson 55 · 3 Late interaction"), rel=["reranking", "embedding"]),
 dict(id="learning-to-rank", name="Learning to rank", also="LTR", defn="Training a model to order search results from signals such as word-match scores and vector similarities, using questions whose relevant results are known.",
      phys="A logistic regression on four signals matched BM25 on the course, leaning on BM25 and word coverage.", first=(F + "#measure", "Lesson 55 · 4 Measured"), rel=["reranking", "logistic-regression"]),
]
