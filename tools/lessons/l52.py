"""Lesson 52 · Embeddings.
Experiment (course machine, NumPy, /home/user/s9/l52/exp.py with rk.py): the course corpus in 388 chunks of 200 words, 60 questions.
TF-IDF over 3,119 words (seen in at least two chunks), LSA by SVD of the TF-IDF matrix at 16 to 256 numbers. Results in l52_results.json:
BM25 hit@1 0.82, hit@5 0.95; TF-IDF cosine 0.72 / 0.92; LSA 128: 0.62 / 0.90; LSA 256: 0.68 / 0.90; on the 24 questions in other words,
hit@1 BM25 0.71, TF-IDF 0.58, LSA 128 0.54. Storage for 388 vectors of 128: 198,656 bytes float32, 49,664 int8 (hit@5 0.90 both),
6,208 one bit (hit@5 0.75). Leakage: of the 10 words read back from each LSA vector (vector times the SVD basis), 99.5% are in the chunk.
Sources read: all-MiniLM-L6-v2 model card (Apache-2.0, 384 numbers, over 1 billion training pairs); BEIR (Thakur et al., arXiv 2104.08663,
"BM25 is a robust baseline"); Morris et al., arXiv 2310.06816 (recover 92% of 32-token inputs exactly; full names from clinical notes).
Not run here: any neural embedding model (its weights are on a site this machine cannot reach); the notebook has the Colab cell.
Reading: Jurafsky and Martin, SLP3 draft, chapter 5, Embeddings, and chapter 11, Information Retrieval and RAG (titles checked)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s9common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l52_results.json")))
L = R["lsa"]; BM = R["bm25"]; TF = R["tfidf"]; ST = R["store"]
def pc(v): return f"{v * 100:.0f}%"

S = []
S.append(dict(id="why", toc="Why vectors", h2="Why turn text into vectors?", body=f'''
  <p>Lesson 51 found that word matching put the answer in the top five for every question that shared words with it, but missed one in eight of the questions asked in other words. “Same circuit board photo ending up in both training and test sets” shares almost nothing with “the same board photographed twice, one copy in training and one in testing”, yet they mean the same.</p>
  <p>An <a href="{G}embedding">embedding</a> turns a piece of text into a list of numbers, a vector, chosen so that texts about the same thing get vectors that point the same way. Then “how alike are these two texts?” becomes Lesson 1’s cosine similarity, and search becomes “find the chunks whose vectors point closest to the question’s”. Lesson 1 called this <a href="{G}semantic-search">semantic search</a>; this lesson builds the vectors, measures them on the course, and is honest about where small home-made ones stop.</p>
'''))

S.append(dict(id="tfidf", toc="TF-IDF", h2="From counts to vectors: TF-IDF", body=f'''
  <p>The simplest text vector has one slot per word in the vocabulary: {R["vocab"]:,} slots for the course (words that appear in at least two chunks). Put a number in the slot of each word the text uses. Which number? Two ideas, multiplied together, give <a href="{G}tf-idf">TF-IDF</a>:</p>
  <ul>
   <li><b>Term frequency (TF):</b> a word used often in this text matters more. We use 1 + log(count), so the tenth use adds less than the second. Every log on this page is a natural log (base e).</li>
   <li><b>Inverse document frequency (IDF):</b> a word found in every chunk tells you nothing. IDF = log(N ÷ df) + 1, where N is the number of chunks and df the number that contain the word.</li>
  </ul>
  <p><b>Worked example.</b> Of the 388 chunks, “drone” appears in 91, “filter” in 25 and “kalman” in 8. Their IDFs: log(388 ÷ 91) + 1 = 2.45, log(388 ÷ 25) + 1 = 3.74, log(388 ÷ 8) + 1 = 4.88. Rare words weigh more. The question “which spacecraft computer used a Kalman filter” becomes a vector with four non-zero slots: kalman 0.61, computer 0.51, filter 0.47, used 0.39 after scaling to length 1. (“Spacecraft” appears in only one chunk, so it is not in the vocabulary, a small loss to remember.)</p>
  <p>A TF-IDF vector is a word-matching vector in disguise: two texts score high only if they share words. On the course it found the answer first for {pc(TF["hit1"])} of questions, below BM25’s {pc(BM["hit1"])}; BM25 (Lesson 54) is a better-tuned version of the same idea.</p>
'''))

S.append(dict(id="lsa", toc="Squeezing meaning", h2="Squeezing: words that keep the same company", body=f'''
  <p>To match texts that use different words, the vector must know that some words go together. Lesson 11’s PCA found the few directions that carry most of the variation in data. Do the same to the TF-IDF matrix (388 chunks × {R["vocab"]:,} words) with the singular value decomposition and keep the top k directions: every chunk becomes k numbers instead of thousands. This is <a href="{G}latent-semantic-analysis">latent semantic analysis</a> (LSA), the first embedding that worked, from 1990.</p>
  <p>Words that appear in the same chunks end up with similar directions, so they count as near each other even when a question uses one and the answer the other. The nearest words in the course’s 128-number LSA, by cosine:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>word</th><th>its nearest words</th></tr></thead><tbody>
   {"".join(f'<tr><td><b>{w}</b></td><td>{", ".join(f"{a} ({b:.2f})" for a, b in nb[:5])}</td></tr>' for w, nb in R["neighbours"].items() if w in ("voice", "tree", "kalman", "reward", "drone"))}
  </tbody></table></div>
  <p>Some are right in a satisfying way: “voice” sits by speak, speaking, spoken and speech, words it never needed to share a chunk with exactly. Others show what the method learned instead of meaning: “kalman” sits by “optimal” and “drifting” because one lesson uses all of them, and “drone” by “pid”. LSA learns the company words keep <i>in these 72,705 words</i>, nothing more.</p>
  {quizbox("q1")}
'''))

STEPS = stepper_html("embsteps", "Worked example: from a question to a point",
    "The question about the Apollo computer, through each step. Press Play, or use Back and Next.",
    "Step-through: words, counts, TF-IDF weights, projection to a few numbers, scaling to length one, cosine with a chunk", viewbox="0 0 420 300")

S.append(dict(id="steps", toc="Step by step", h2="One question, step by step", body=f'''
  {STEPS}
  <p>Every chunk went through the same steps once, when the index was built. At question time only the question is turned into a vector, and comparing it with all 388 chunks is one matrix-vector product: {R["query_ms"]:.2f} ms per question on the course machine.</p>
'''))

S.append(dict(id="neural", toc="Neural embeddings", h2="Neural embeddings: trained on a billion pairs", body=f'''
  <p>Today’s embeddings come from small transformers (Lesson 31) trained for exactly this job. Show the model pairs of texts that belong together, a question and its answer, a title and its article, two halves of the same paragraph, and a batch of texts that do not. The loss pulls each pair’s vectors together and pushes the others apart, a <a href="{G}contrastive-learning">contrastive</a> objective (the same idea trained CLIP, the image encoder Lesson 37 mentioned, to put pictures next to their captions). A <a href="{G}sentence-embedding">sentence embedding</a> model is the result.</p>
  <p>A common small open one is <b>all-MiniLM-L6-v2</b>: according to its model card it maps text to 384 numbers, was trained on over a billion sentence pairs, and is released under the Apache-2.0 licence. It knows that “photo” and “photographed”, “circuit board” and “board”, “sudoku” and “puzzle” belong together, because it has seen them together millions of times.</p>
  <p>We could not run it on the course machine: its weights are on a site this machine cannot reach, so this page gives no numbers of our own for it. The notebook has a cell that runs it in Colab on the same 60 questions and prints the same table. One caution from the research before you expect miracles: the BEIR benchmark (Thakur and others, 2021) tested many retrievers on 18 datasets they were not trained on and found that “BM25 is a robust baseline”. A neural model trained on one kind of text can fall behind word matching on another. Measure on your own documents.</p>
'''))

ROWS = [("BM25 (word matching, Lesson 54)", BM), ("TF-IDF cosine", TF)] + [(f"LSA, {k} numbers", L[k]) for k in ("16", "32", "64", "128", "256")]
S.append(dict(id="measure", toc="Measured", h2="Measured: home-made vectors against word matching", body=f'''
  <div class="scroll-x"><table class="wtab"><thead><tr><th>search</th><th>found first</th><th>in the top 5</th><th>found first, questions in other words</th></tr></thead><tbody>
   {"".join(f'<tr><td>{n}</td><td class="num">{pc(v["hit1"])}</td><td class="num">{pc(v["hit5"])}</td><td class="num">{pc(v["hit1_meaning"])}</td></tr>' for n, v in ROWS)}
  </tbody></table></div>
  <p>Read it plainly: on these questions, vectors learned from the course alone did not beat word matching, not even on the questions written in other words. More numbers helped overall (16 numbers find only {pc(L["16"]["hit1"])} first, 256 find {pc(L["256"]["hit1"])}), though not in a straight line: on the questions in other words, found first went {", ".join(pc(L[k]["hit1_meaning"]) for k in ["16", "32", "64", "128", "256"])} from 16 to 256 numbers, dipping at 32. It never got past BM25. Three reasons:</p>
  <ul>
   <li><b>Too little text to learn from.</b> 72,705 words teach LSA which words share lessons, not what words mean. Neural models learn from millions of times more.</li>
   <li><b>Squeezing blurs.</b> Squashing {R["vocab"]:,} slots into 128 merges rare, telling words like “Apollo” with their neighbours, and rare words are exactly what finds a specific passage.</li>
   <li><b>Even our “other words” questions share a rare word or two</b> with their answers (“sudoku” is not in the answer, but “guesses” is), and BM25 jumps on those.</li>
  </ul>
  <p>This is not a reason to skip vectors. It is a reason to keep word matching beside them and to measure both, which is exactly what Lesson 54 does.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Embedding lab", h2="Try it: neighbours and similarity", body='''
  <p>The course’s own LSA, with 64 numbers per word, running in your browser.</p>
  <div class="ctl"><label for="ew">A word</label><input id="ew" value="voice" size="14"><button id="ego" class="pri">Nearest words</button></div>
  <div class="res" id="eres" aria-live="polite"></div>
  <div class="ctl"><label for="ea">Text A</label><input id="ea" size="44" value="same circuit board photo in both training and test sets"></div>
  <div class="ctl"><label for="eb">Text B</label><input id="eb" size="44" value="the same board photographed twice, one copy in training and one in testing"><button id="ecmp">Compare</button></div>
  <div class="res" id="ecres" aria-live="polite"></div>
  <ol class="try">
   <li>Try “reward”, “tree” and “camera”. Which neighbours are about meaning, and which are just from the same lesson?</li>
   <li>Compare two texts with no word in common but the same meaning. Does the LSA cosine notice, and does TF-IDF?</li>
   <li>Type a word the course never uses. What happens, and why?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: how small can a vector be?", body=f'''
  <p>Every chunk’s vector sits in memory for every search, so its size matters on a small board. The 388 course chunks with 128 numbers each:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>stored as</th><th>bytes</th><th>found in the top 5</th></tr></thead><tbody>
   <tr><td>32-bit floats</td><td class="num">{ST["f32_bytes"]:,}</td><td class="num">{pc(ST["hit5_f32"])}</td></tr>
   <tr><td>8-bit integers (Lesson 23)</td><td class="num">{ST["i8_bytes"]:,}</td><td class="num">{pc(ST["hit5_i8"])}</td></tr>
   <tr><td>1 bit per number (the sign)</td><td class="num">{ST["bit_bytes"]:,}</td><td class="num">{pc(ST["hit5_bit"])}</td></tr>
  </tbody></table></div>
  <ul>
   <li>8 bits lost nothing measurable here at a quarter of the memory. One bit kept most of the ranking at a thirty-second, and comparing bit vectors is a count of matching bits, which small processors do very fast; a common pattern is to search with bits and re-check the best hundred with full numbers.</li>
   <li>A million chunks at 384 float32 numbers, all-MiniLM’s size, is 1.5 GB: too much for many boards; at one bit it is 48 MB.</li>
   <li>Building the course’s TF-IDF took {R["tfidf_build_ms"]} ms and its LSA about a quarter of a second on the course machine (an Intel Xeon at 2.10 GHz); a neural model must run once per chunk, which on a small board is the slow part of ingestion. A small board will differ from these numbers; measure there.</li>
  </ul>
'''))

LK = R["leak_all"]; LX = R["leak"]
S.append(dict(id="security", toc="Security corner", h2="Security corner: a vector is not a disguise", body=f'''
  <p>It is tempting to think that a list of numbers hides the text it came from, so vectors can be shared or sent to an outside service. They cannot.</p>
  <p><b>Try it on LSA.</b> Multiply a chunk’s vector back by the SVD’s directions and list the ten words with the largest values. For the opening of Lesson 47 that gives: {", ".join(LX["lsa_top"])}. Over all {LK["n"]} full-size chunks, {LK["mean"] * 100:.1f}% of the ten words read back this way really are in the chunk (never fewer than {LK["min"] * 100:.0f}%). The vector is a summary anyone with the model can read.</p>
  <p>Neural embeddings are harder to read back, but not safe. Morris and colleagues (2023) trained a model that rebuilt 92% of 32-token texts exactly from their embeddings, and recovered full names from embeddings of clinical notes.</p>
  <p>The rules that follow: treat an embedding as being as private as the text it came from; keep the embedding model and the index on the same side of the wall as the documents (on an air-gapped network, both stay inside); and apply the same access rules to the vector index as to the documents, which Lesson 53 builds into the search itself.</p>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where embeddings are used", body='''
  <ul>
   <li><b>Search by meaning:</b> help desks, manuals and code search, almost always beside word search.</li>
   <li><b>Finding duplicates:</b> the same fault reported in different words, the same question asked twice.</li>
   <li><b>Grouping and recommending:</b> cluster support tickets by topic (Lesson 11’s k-means on vectors), or suggest similar articles.</li>
   <li><b>Memory for agents:</b> Stage 10’s agents store what happened as vectors and look it up later.</li>
  </ul>
  <p>Two cautions. An embedding model has its own idea of “similar”, learned from its training text: a general model may think “bus” (the vehicle) and “bus” (the wire) are close. And vectors from two different models cannot be compared; change the model and every chunk must be embedded again.</p>
'''))

ROUTE = [("Text to numbers", "Sections 1–4 · why, TF-IDF, LSA, one question step by step", ["why", "tfidf", "lsa", "steps"]),
         ("How good is it?", "Sections 5–7 · neural embeddings, the measured table, the lab", ["neural", "measure", "lab"]),
         ("Size and safety", "Sections 8–10, the quiz, then the notebook", ["edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why does IDF give “kalman” more weight than “drone” in the course?", ["Because “kalman” is the longer of the two words in the question", "It appears in far fewer chunks, so it tells more", "It is in the question", "It is a name"], 1, "8 chunks against 91: log(388 ÷ 8) + 1 = 4.88.",
   ["Length is not counted.", None, "Both can be in questions.", "Names are not special."]],
  ["What does LSA learn that TF-IDF does not?", ["How to spell the words of the course correctly", "Which words tend to appear in the same chunks", "The meaning of every English word", "Word order"], 1, "Shared company gives similar directions.",
   ["Not its job.", None, "Only the course’s company, not meaning in general.", "It ignores order."]],
 ],
 "q2": [
  ["The course’s 256-number LSA found the answer first 68% of the time, BM25 82%. Why so far behind?", ["Because 256 numbers are far too many for 388 chunks", "72,705 words are too few to learn meaning from", "BM25 cheats", "LSA ignores the question"], 1, "Neural models learn from millions of times more text.",
   ["More numbers helped.", None, "It just matches words well.", "It uses the question."]],
  ["What did the BEIR benchmark find about BM25?", ["It was never close to any of the neural retrievers", "It is a robust baseline on unseen datasets", "It needs a GPU", "It was dropped"], 1, "A neural model trained on one kind of text can fall behind on another.",
   ["It was often close or better.", None, "It runs on a CPU.", "It was the reference."]],
 ],
 "final": [
  ["What is an embedding?", ["A database table that stores each text with its title", "A list of numbers chosen so similar texts point the same way", "A compressed text file", "A search query"], 1, "Similarity becomes cosine between vectors.",
   ["That is storage.", None, "It cannot be decompressed.", "Queries are embedded too, but it is not one."]],
  ["A word appears in all 388 chunks. What is its IDF?", ["log(388) + 1, the largest possible", "log(1) + 1 = 1, the smallest", "0", "388"], 1, "N ÷ df = 1, log 1 = 0.",
   ["That is for a word in one chunk.", None, "The +1 keeps it at 1.", "Not a count."]],
  ["Why can “spacecraft” not help the question about the Apollo computer?", ["The embedding model forgets the first word of every question", "It is in only one chunk, so it is not in the vocabulary", "It is a stop word", "It is too long"], 1, "Words seen in fewer than two chunks were dropped.",
   ["Order does not matter here.", None, "It is not on the list.", "Length is not counted."]],
  ["How was all-MiniLM-L6-v2 trained, according to its card?", ["By squeezing the word counts of Wikipedia with an SVD", "On over a billion text pairs, pulling pairs together", "On the course", "By hand"], 1, "A contrastive objective over pairs.",
   ["That is LSA.", None, "It has never seen the course.", "No."]],
  ["Storing the course vectors in 8 bits instead of 32 changed the top-5 score how?", ["It halved it, from 90% to about 45%", "Not at all: 90% both ways", "It rose to 100%", "It fell to 0"], 1, "A quarter of the memory for the same ranking here.",
   ["Nothing like that.", None, "No change either way.", "No."]],
  ["About what share of the ten words read back from a course LSA vector really appear in its chunk?", ["About 10%", "About 50%", "About 75%", "About 99%"], 3, "99.5% on average.",
   ["Far more.", "Far more.", "More.", None]],
  ["What follows from the embedding-inversion results?", ["Embeddings can be shared freely because numbers are safe", "Treat a vector as private as the text it came from", "Use longer vectors", "Delete the text and keep the vectors"], 1, "Vectors leak; apply the same access rules.",
   ["They leak.", None, "Length does not hide it.", "The vectors still leak it."]],
  ["You switch to a new embedding model. What must happen?", ["Nothing: vectors from all models can be compared directly", "Every chunk must be embedded again", "Only the questions change", "The chunks must be cut again"], 1, "Vectors from two models live in different spaces.",
   ["They cannot.", None, "The chunks must match the questions.", "The chunks can stay."]],
 ],
}

STEPSJS = r'''
const ES=[['The question','“which spacecraft computer used a Kalman filter”',''],
 ['Words','Lower case, drop the small words (which, a): five words are left.','spacecraft · computer · used · kalman · filter'],
 ['TF-IDF','“spacecraft” is not in the vocabulary. Each other word gets (1 + log count) × IDF.','kalman 4.88 · computer 4.07 · filter 3.74 · used 3.11'],
 ['Scale to length 1','Divide by the vector’s length, so long and short texts compare fairly.','kalman 0.61 · computer 0.51 · filter 0.47 · used 0.39'],
 ['Squeeze, then compare','Project onto the top directions of the SVD, scale again, and take the cosine with every chunk. The highest wins.','cos θ = q · c']];
function drawE(st){let h='';const W=[['kalman',0.61],['computer',0.51],['filter',0.47],['used',0.39]];
 h+=`<text x="20" y="34" style="font:600 13px var(--f-body);fill:var(--ink)">which spacecraft computer used a Kalman filter</text>`;
 if(st>=1){['spacecraft','computer','used','kalman','filter'].forEach((w,i)=>{const gone=st>=2&&w==='spacecraft';h+=`<rect x="${20+i*78}" y="52" width="72" height="26" rx="6" style="fill:${gone?'var(--line)':'var(--card)'};stroke:var(--line2)"/><text x="${56+i*78}" y="70" text-anchor="middle" style="font:12px var(--f-mono);fill:${gone?'var(--mute)':'var(--ink)'}">${w}</text>`})}
 if(st>=2){const raw=[4.88,4.07,3.74,3.11],sc=st>=3?W.map(x=>x[1]):raw.map(x=>x/8);W.forEach(([w],i)=>{const v=sc[i];h+=`<text x="20" y="${118+i*30}" style="font:12px var(--f-mono);fill:var(--ink)">${w}</text><rect x="110" y="${106+i*30}" width="${v*250}" height="16" rx="4" style="fill:var(--acc)"/><text x="${116+v*250}" y="${119+i*30}" style="font:12px var(--f-mono);fill:var(--mute)">${st>=3?v.toFixed(2):raw[i].toFixed(2)}</text>`})}
 if(st>=4){const cx=320,cy=260;h+=`<circle cx="${cx}" cy="${cy}" r="3" style="fill:var(--mute)"/>`;const A=[-0.6,-1.9],B=[-0.35,-1.7],C2=[0.9,-1.2];
  [[A,'question','var(--acc)'],[B,'Apollo chunk','var(--ok)'],[C2,'other chunk','var(--mute)']].forEach(([v,l,c])=>{const n=Math.hypot(v[0],v[1]);h+=`<line x1="${cx}" y1="${cy}" x2="${cx+v[0]/n*80}" y2="${cy+v[1]/n*80}" style="stroke:${c};stroke-width:3"/><text x="${cx+v[0]/n*92}" y="${cy+v[1]/n*92}" text-anchor="middle" style="font:600 11px var(--f-body);fill:${c}">${l}</text>`})}
 return h}
AM.stepper('embsteps',{steps:ES,draw:drawE});
'''

LABJS = r'''
const $=id=>document.getElementById(id);let P=null,WV=null,STOP=null,IX=null;
const tok=t=>(t.toLowerCase().replace(/’/g,"'").match(/[a-z0-9]+(?:[.'][a-z0-9]+)*/g)||[]).filter(w=>!STOP.has(w));
function norm(v){let s=0;for(const x of v)s+=x*x;s=Math.sqrt(s)||1;return v.map(x=>x/s)}
function tfidf(t){const c=new Map();for(const w of tok(t))if(IX.has(w))c.set(IX.get(w),(c.get(IX.get(w))||0)+1);const out=new Map();let s=0;for(const[i,f]of c){const v=(1+Math.log(f))*P.idf[i];out.set(i,v);s+=v*v}s=Math.sqrt(s)||1;for(const[i,v]of out)out.set(i,v/s);return out}
function lsa(m){const k=P.S.length,v=new Array(k).fill(0);for(const[i,x]of m){const r=P.Vt[i];for(let j=0;j<k;j++)v[j]+=x*r[j]}return norm(v)}
function nearest(){const w=$('ew').value.trim().toLowerCase();if(!IX.has(w)){$('eres').innerHTML=`<div><span>${w}</span><b>not in the course vocabulary (seen in fewer than two chunks, or a small word)</b></div>`;return}
 const a=WV[IX.get(w)];const sc=WV.map((b,i)=>[i,b.reduce((s,x,j)=>s+x*a[j],0)]).sort((x,y)=>y[1]-x[1]).slice(1,11);
 $('eres').innerHTML=`<div><span>Nearest to “${w}”</span><b>${sc.map(([i,s])=>P.vocab[i]+' <span class="num">'+s.toFixed(2)+'</span>').join(', ')}</b></div>`}
function cmp(){const A=tfidf($('ea').value),B=tfidf($('eb').value);let t=0;for(const[i,v]of A)if(B.has(i))t+=v*B.get(i);const la=lsa(A),lb=lsa(B);const c=la.reduce((s,x,j)=>s+x*lb[j],0);
 const shared=[...A.keys()].filter(i=>B.has(i)).map(i=>P.vocab[i]);
 $('ecres').innerHTML=`<div><span>Shared words</span><b>${shared.join(', ')||'none'}</b></div><div><span>TF-IDF cosine</span><b class="num">${t.toFixed(2)}</b></div><div><span>LSA cosine (64 numbers)</span><b class="num">${c.toFixed(2)}</b></div>`}
fetch('../../notebooks/data/search-pack.json').then(r=>r.json()).then(p=>{P=p;STOP=new Set(p.stop);IX=new Map(p.vocab.map((w,i)=>[w,i]));
 WV=p.Vt.map(r=>norm(r.map((x,j)=>x*p.S[j])));$('ego').onclick=nearest;$('ew').onkeydown=e=>{if(e.key==='Enter')nearest()};$('ecmp').onclick=cmp;nearest();cmp()}).catch(()=>{$('eres').textContent='The course vectors could not be loaded here; the notebook builds the same ones.'});
'''

LESSON = dict(
    num=52, slug="52-embeddings", stage=9, stage_name="Knowledge representation, ingestion and retrieval", concept="embeddings",
    title="Embeddings", short="Embeddings",
    lede="Turn every chunk into a vector so that texts about the same thing point the same way. You will build TF-IDF and LSA vectors from the course, look at which words they think belong together, measure them honestly against word matching, shrink them to a bit per number, and read the text back out of them.",
    minutes=50, needs="needs Lessons 1 and 31",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-52-embeddings.ipynb",
    nb_note="Everything but the last cell runs in the browser version; the last cell runs a neural embedding model and needs Colab or your own computer.",
    nb_intro="Now build it yourself: TF-IDF vectors for the course, LSA at several sizes, the measured table, vectors in 8 bits and 1 bit, words read back out of a vector, and in Colab a real sentence-embedding model on the same questions.",
    keyterms=[("embedding", "embedding"), ("tf-idf", "TF-IDF"), ("latent-semantic-analysis", "latent semantic analysis"), ("sentence-embedding", "sentence embedding"), ("embedding-inversion", "embedding inversion")],
    prev=("Lesson 51 · Ingestion and chunking", "From documents to pieces a search can find.", "../51-ingestion-chunking/"),
    next=("Lesson 53 · Vector databases and indexes", "Find the nearest vectors among millions without checking them all.", "../53-vector-indexes/"),
    next_text="Comparing a question with every vector is fine for 388 chunks and too slow for millions. Lesson 53 builds the two index structures every vector database uses, IVF and HNSW, measures how much they skip and what they miss, and puts access rules into the search.",
    read='Jurafsky and Martin, <a href="https://web.stanford.edu/~jurafsky/slp3/"><i>Speech and Language Processing</i></a> (3rd edition draft, free), chapter 5, Embeddings; then chapter 11, Information Retrieval and RAG, for how they are used in search.',
)

CHEAT = dict(
    lede="TF-IDF, LSA, neural embeddings, what they scored on the course, and the safety rule. Prints on one sheet.",
    key_aria="TF-IDF weight is one plus the log of the count, times the log of N over document frequency plus one; similarity is the cosine of two unit vectors",
    key=[(None, "w = (1 + log tf) · (log(N ÷ df) + 1)", "TF-IDF", "kalman 4.88, drone 2.45"), ("Similarity", "cos θ = a · b for unit vectors", "Compare", "one matrix product per question")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>An <a href="../../../glossary/#embedding">embedding</a> puts texts as points so that similar meaning means similar direction. <a href="../../../glossary/#tf-idf">TF-IDF</a> is word matching in vector form; <a href="../../../glossary/#latent-semantic-analysis">LSA</a> squeezes it so words that share company merge; neural models learn meaning from a billion pairs.</p>'),
     dict(h="The course, found first", body='<table><tr><td>BM25</td><td class="eq">82%</td></tr><tr><td>TF-IDF</td><td class="eq">72%</td></tr><tr><td>LSA 64</td><td class="eq">50%</td></tr><tr><td>LSA 128</td><td class="eq">62%</td></tr><tr><td>LSA 256</td><td class="eq">68%</td></tr></table>'),
     dict(h="Size (388 × 128)", body='<table><tr><td>float32</td><td class="eq">199 KB, 90% in 5</td></tr><tr><td>int8</td><td class="eq">50 KB, 90%</td></tr><tr><td>1 bit</td><td class="eq">6 KB, 75%</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Keep word search beside vectors.</li><li>Vectors leak their text: 99.5% of words read back.</li><li>New model, embed everything again.</li><li>Measure on your own documents.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>X = tfidf_matrix(chunks)                           # rows scaled to length 1\nU, S, Vt = np.linalg.svd(X, full_matrices=False); E = normalise(X @ Vt[:k].T)\nscores = E @ normalise(tfidf(question) @ Vt[:k].T)  # cosine with every chunk</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Every cell but the last is plain Python and NumPy and runs in the browser lab; "
          "the last runs a neural embedding model and needs Colab or your own computer.")

C1 = K.LOAD + "\n" + K.TOKENS + "\n" + K.CHUNKERS + "\n" + K.BM25 + "\n" + K.TFIDF + "\n" + K.EVAL + '''
C = build_chunks(D, chunk_fixed, size=200); T = [c["text"] for c in C]
tf = TfIdf(T); bm = BM25(T)
print(len(T), "chunks,", len(tf.vocab), "words in the vocabulary")
q = "which spacecraft computer used a Kalman filter"; v = tf.vec(q)
print(tokens(q), "->", [(tf.vocab[i], round(float(v[i]), 2)) for i in np.argsort(-v)[:5]])'''

C2 = '''def show(name, scorer):
    a = evaluate(C, Q, D, scorer); m = evaluate(C, [q for q in Q if q["kind"] == "meaning"], D, scorer)
    print(f"{name:<14} found first {a['hit@1']:.0%}   in top 5 {a['hit@5']:.0%}   first, other-words questions {m['hit@1']:.0%}")
show("BM25", bm.scores); show("TF-IDF", tf.scores)
for k in (16, 32, 64, 128, 256):
    show(f"LSA {k}", LSA(tf, k).scores)'''

C3 = '''ls = LSA(tf, 128); WV = ls.word_vectors()
def nearest_words(w, n=6):
    i = tf.ix[w]; s = WV @ WV[i]; return [(tf.vocab[j], round(float(s[j]), 2)) for j in np.argsort(-s)[1:n + 1]]
for w in ("voice", "tree", "kalman", "reward", "drone"):
    print(f"{w:<8}", nearest_words(w))'''

C4 = '''E = ls.E.astype(np.float32); QV = np.stack([ls.vec(q["question"]) for q in Q])
def top5(Emat, qmat):
    return float(np.mean([any(relevant(C[i], q, D_by) for i in np.argsort(-(Emat @ qmat[k]))[:5]) for k, q in enumerate(Q)]))
s = np.abs(E).max(); E8 = np.round(E / s * 127).astype(np.int8)
print(f"float32: {E.nbytes:,} bytes, found in top 5 {top5(E, QV):.0%}")
print(f"int8:    {E8.nbytes:,} bytes, found in top 5 {top5(E8.astype(np.float32), QV):.0%}")
print(f"1 bit:   {E.shape[0] * E.shape[1] // 8:,} bytes, found in top 5 {top5(np.where(E > 0, 1.0, -1.0), np.where(QV > 0, 1.0, -1.0)):.0%}")
# security corner: read words back out of a vector
i = next(k for k, c in enumerate(C) if c["doc"] == "L47" and len(c["text"].split()) > 150)
back = ls.E[i] @ ls.Vt
print("words read back from one vector:", [tf.vocab[j] for j in np.argsort(-back)[:10]])'''

C5 = '''# Colab or your own computer only: a real sentence-embedding model on the same 60 questions.
# In Colab first run:  !pip install -q sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")      # Apache-2.0, 384 numbers per text
    EM = model.encode(T, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    neural = lambda q: EM @ model.encode([q], normalize_embeddings=True)[0]
    show("all-MiniLM", neural)
    show("BM25 + MiniLM", lambda q: rrf(bm.scores(q), neural(q)))
except Exception as e:
    print("This cell needs the sentence-transformers library and internet access to its model (Colab has both).", type(e).__name__)'''

NOTEBOOK = [
 ("md", "## 1. The course as TF-IDF vectors"),
 ("code", C1),
 ("md", "## 2. Word matching against home-made vectors"),
 ("code", C2),
 ("md", "## 3. Which words does LSA think belong together?"),
 ("code", C3),
 ("md", "## 4. Edge and security: smaller vectors, and reading words back out"),
 ("code", C4),
 ("md", "## 5. A real sentence-embedding model (Colab or your own computer)\n\nIt uses `rrf` from Lesson 54 to combine it with BM25, so the fusion function comes first."),
 ("code", K.FUSION + "\n" + C5),
 ("md", "## Try changing this\n\n- Keep only words seen in five or more chunks (`TfIdf(T, min_df=5)`). Does LSA get better or worse?\n- Build LSA from 100-word chunks instead. What changes?\n- In Colab, run section 5. Does the neural model beat BM25 on the questions in other words? On all 60?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l52_yt.py"))

F = "../lessons/52-embeddings/"
TERMS = [
 dict(id="tf-idf", name="TF-IDF", also="term frequency–inverse document frequency", defn="A word weight that grows with how often the word is used in a text and shrinks with how many texts use it; a text becomes a vector of these weights.",
      phys="In the course, “kalman” (in 8 of 388 chunks) weighs 4.88 and “drone” (in 91) only 2.45.", first=(F + "#tfidf", "Lesson 52 · 2 TF-IDF"), rel=["embedding", "bm25"]),
 dict(id="latent-semantic-analysis", name="Latent semantic analysis", also="LSA, latent semantic indexing", defn="Squeezing a matrix of word counts with the singular value decomposition, keeping the top directions, so that words appearing in the same texts get similar vectors.",
      phys="In the course’s LSA, “voice” sits next to speak, spoken and speech.", first=(F + "#lsa", "Lesson 52 · 3 Squeezing"), rel=["tf-idf", "embedding", "pca"]),
 dict(id="sentence-embedding", name="Sentence embedding", also="text embedding", defn="A vector for a whole sentence or passage, produced by a model trained so that texts with the same meaning get nearby vectors.",
      phys="all-MiniLM-L6-v2 turns any passage into 384 numbers; it learned from over a billion text pairs.", first=(F + "#neural", "Lesson 52 · 5 Neural embeddings"), rel=["embedding", "contrastive-learning"]),
 dict(id="contrastive-learning", name="Contrastive learning", also="contrastive loss", defn="Training that pulls the vectors of matching pairs (a question and its answer, a picture and its caption) together and pushes non-matching ones in the same batch apart.",
      phys="Shown “photo of a board” beside “board photographed twice” many times, a model learns to give them nearby vectors.", first=(F + "#neural", "Lesson 52 · 5 Neural embeddings"), rel=["sentence-embedding", "embedding"]),
 dict(id="embedding-inversion", name="Embedding inversion", also="reading text back from vectors", defn="Recovering the words, or the exact text, that an embedding was computed from; the reason vectors must be protected like the text itself.",
      phys="99.5% of the ten words read back from each course LSA vector really are in its chunk.", first=(F + "#security", "Lesson 52 · 9 Security corner"), rel=["embedding"]),
]
