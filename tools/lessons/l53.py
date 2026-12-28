"""Lesson 53 · Vector databases and indexes (HNSW, IVF).
Experiment (course machine, NumPy and plain Python, /home/user/s9/l53/exp.py with idx.py = l53_idx_ref.py): 20,000 unit vectors of 64
numbers with few real directions (a 12-number hidden position in 200 loose groups, spread to 64 numbers plus noise), 200 held-out questions,
truth = exact top 10. Brute force 0.37 ms per question (NumPy). IVF with 141 lists (k-means, 20 rounds, built in 0.31 s): recall@10 0.84,
0.92, 0.97, 0.99, 1.00 at 1, 2, 4, 8, 16 lists probed, comparing 295 to 2,461 vectors. HNSW (M 8, 16 links on the bottom layer, ef build 64,
neighbour-selection heuristic; built in 24.6 s in Python, 279,124 links, 7 layers): recall@10 0.96, 0.995, 0.999 at ef 10, 20, 40, with
146, 194, 271 comparisons. Same sizes on vectors with no structure (200 centres, noise 2.0 in all 64 numbers): IVF 0.83 at 32 lists,
HNSW 0.78 at ef 160 with 1,776 comparisons. Brute force on random float32 vectors of 64: 100,000 in 0.87 ms, 1,000,000 in 11.46 ms
(256 MB). Access control (/home/user/s9/l53/acl.py): a quarter of the groups restricted; filtering after the search leaves 6.9 of 10
results on average and none for 45 of 200 questions; filtering before it always returns 10.
Sources read: Malkov and Yashunin, arXiv 1603.09320 (layers, logarithmic scaling, neighbour heuristic); hnswlib LICENSE (Apache 2.0);
FAISS LICENSE (MIT). Reading: Lin, Nogueira and Yates, Pretrained Transformers for Text Ranking, chapter 5, Learned Dense Representations
for Ranking, section 5.2 Nearest Neighbor Search (titles checked)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l53_results.json")))
IV = R["ivf"]; HN = R["hnsw"]; UN = R["unstructured"]; AC = R["acl"]; BS = R["brute_scale"]
def pc(v): return f"{v * 100:.0f}%"
def rc(v): return f"{v:.3f}".rstrip("0").rstrip(".") if v < 1 else "1.00"

S = []
S.append(dict(id="why", toc="Why an index", h2="Why not just compare with every vector?", body=f'''
  <p>Lesson 52 searched by comparing the question’s vector with all 388 chunk vectors: one matrix product, a fraction of a millisecond. That is the right answer for a few thousand chunks, and many real systems never need more. It stops being right as the collection grows. Measured with NumPy on the course machine, comparing one question with 100,000 vectors of 64 numbers took {BS["100000"]["ms"]} ms, and with a million {BS["1000000"]["ms"]:.1f} ms, reading {BS["1000000"]["mb"]} MB of memory for every question. A million 384-number vectors from Lesson 52’s neural model would be six times that.</p>
  <p>A <a href="{G}vector-index">vector index</a> finds the nearest vectors while looking at only a small share of them. The price is that it may miss a few: it is an <a href="{G}approximate-nearest-neighbour">approximate nearest-neighbour</a> search. The number to watch is <b>recall@10</b>: of the true ten nearest, how many did the index return? A <a href="{G}vector-database">vector database</a> is such an index plus the dull, vital parts: storing the text and metadata beside each vector, adding and deleting, saving to disk, and checking who may see what.</p>
  <p>Think of finding the ten people in a city who live nearest you. Knocking on every door works but takes all year. Two shortcuts: look only in your own district and the next few (that is IVF), or ask a neighbour who knows someone further along, who knows someone further still, until nobody knows anyone closer (that is HNSW).</p>
'''))

S.append(dict(id="ivf", toc="IVF", h2="IVF: sort the vectors into districts", body=f'''
  <p>An <a href="{G}ivf">inverted-file index</a> (IVF) first runs Lesson 11’s k-means on the vectors to find a set of centres, then files every vector in the list of its nearest centre. To search, compare the question with the centres, open the few nearest lists, and compare it only with the vectors inside them. The number of lists opened is <b>nprobe</b>.</p>
  <p>Our test: 20,000 vectors of 64 numbers, built to resemble real embeddings (more on that below), 141 lists (about √20,000), 200 questions with the true top ten worked out by brute force:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>lists opened</th><th>vectors compared</th><th>share of all</th><th>recall@10</th></tr></thead><tbody>
   {"".join(f'<tr><td class="num">{k}</td><td class="num">{v["comps"]:,}</td><td class="num">{v["comps"] / R["N"] * 100:.1f}%</td><td class="num">{rc(v["recall"])}</td></tr>' for k, v in IV.items())}
  </tbody></table></div>
  <p>Opening one list misses about one in six of the true neighbours: they sit just across a district boundary. Four lists catch 97% while comparing under 4% of the vectors; sixteen catch 99.9%, and 32 catch them all. Building took {R["ivf_build_s"]} s. IVF is simple, cheap in memory (one list number per vector) and easy to update, which is why it underlies many large systems.</p>
  {quizbox("q1")}
'''))

STEPS = stepper_html("hnswsteps", "Worked example: a search through HNSW",
    "Twenty points on two layers. Press Play, or use Back and Next.",
    "Step-through of an HNSW search: start at the top layer, move greedily to the closest neighbour, drop a layer, continue until no neighbour is closer", viewbox="0 0 420 320")

S.append(dict(id="hnsw", toc="HNSW", h2="HNSW: a graph of neighbours, in layers", body=f'''
  <p>A <a href="{G}hnsw">hierarchical navigable small world</a> graph (HNSW, Malkov and Yashunin) links every vector to a handful of near neighbours. To search, start somewhere, look at the current point’s neighbours, move to the one closest to the question, and repeat until no neighbour is closer. On its own that can wander for a long time across a big graph. The fix is layers: every point is on the bottom layer, a few on the next, fewer still above, like local roads, main roads and motorways. Start on the top layer, travel far in a few hops, drop a layer, and refine. The paper shows the work then grows only with the logarithm of the number of points.</p>
  {STEPS}
  <p>Two settings matter. <b>M</b> is how many links each point keeps (8 here, 16 on the bottom layer). <b>ef</b> is how many candidates the search keeps in hand on the bottom layer: more means more checking and fewer misses. When linking, the paper’s heuristic skips a candidate that is already well covered by a neighbour it has kept, so links spread in different directions instead of all pointing into one clump; without it our graph got stuck in clumps.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>ef</th><th>vectors compared</th><th>share of all</th><th>recall@10</th></tr></thead><tbody>
   {"".join(f'<tr><td class="num">{k}</td><td class="num">{v["comps"]:,}</td><td class="num">{v["comps"] / R["N"] * 100:.1f}%</td><td class="num">{rc(v["recall"])}</td></tr>' for k, v in HN.items())}
  </tbody></table></div>
  <p>HNSW found 99.5% of the true neighbours comparing only {HN["20"]["comps"]} vectors, under 1% of the collection, about a quarter of what IVF needed for 97%. The price is building time and memory: {R["hnsw_build_s"]} s in plain Python for 20,000 points, and {R["hnsw_links"]:,} links to store. Most vector databases offer HNSW as their default.</p>
'''))

S.append(dict(id="data", toc="Data matters", h2="Indexes rely on structure in the data", body=f'''
  <p>Our test vectors were made to look like real embeddings in one important way: although each has 64 numbers, they really vary along only about a dozen directions, and they fall into loose groups. Lesson 52 saw why real embeddings are like that: 3,119 word slots squeezed into 128 numbers with little lost. Here is the same test on vectors with no such structure, random in all 64 directions:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>index</th><th>setting</th><th>structured: compared, recall@10</th><th>no structure: compared, recall@10</th></tr></thead><tbody>
   <tr><td>IVF</td><td>4 lists</td><td class="num">{IV["4"]["comps"]:,}, {rc(IV["4"]["recall"])}</td><td class="num">{UN["ivf_comps"]["4"]:,}, {rc(UN["ivf"]["4"])}</td></tr>
   <tr><td>IVF</td><td>32 lists</td><td class="num">{IV["32"]["comps"]:,}, {rc(IV["32"]["recall"])}</td><td class="num">{UN["ivf_comps"]["32"]:,}, {rc(UN["ivf"]["32"])}</td></tr>
   <tr><td>HNSW</td><td>ef 40</td><td class="num">{HN["40"]["comps"]:,}, {rc(HN["40"]["recall"])}</td><td class="num">{UN["hnsw_comps"]["40"]:,}, {rc(UN["hnsw"]["40"])}</td></tr>
   <tr><td>HNSW</td><td>ef 160</td><td class="num">{HN["160"]["comps"]:,}, {rc(HN["160"]["recall"])}</td><td class="num">{UN["hnsw_comps"]["160"]:,}, {rc(UN["hnsw"]["160"])}</td></tr>
  </tbody></table></div>
  <p>Each side is its own run: the same settings compare a different number of vectors on each data set, because the lists and links form differently. Without structure both indexes collapse: in 64 truly random directions, almost every point is about equally far from every other, so there are no districts and no useful neighbours. Real embeddings are kinder, but how kind depends on the model and the text. So never trust a recall figure measured on someone else’s data: work out the true top ten by brute force for a few hundred of your own questions and measure.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Index lab", h2="Try it: districts and hops in two dimensions", body='''
  <p>Six hundred points on a plane, so you can see them. The question is the orange star; the true ten nearest are ringed.</p>
  <div class="ctl"><label for="xway">Index</label><select id="xway"><option value="ivf">IVF (districts)</option><option value="hnsw">graph (greedy hops)</option></select>
   <label for="xk">Lists opened / candidates kept</label><input type="range" id="xk" min="1" max="12" step="1" value="2"><output id="xko" class="num">2</output>
   <button id="xnew" class="pri">New question</button></div>
  <svg id="xplot" viewBox="0 0 420 420" width="420" role="img" aria-label="Points, index districts or graph hops, and the true nearest neighbours"></svg>
  <div class="res" id="xres" aria-live="polite"></div>
  <ol class="try">
   <li>With IVF and one list, move the question near a district border. Which true neighbours are missed?</li>
   <li>Switch to the graph. How many points does the search visit before it stops?</li>
   <li>Raise each setting until recall reaches ten of ten. How many points did each compare?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: when brute force wins", body=f'''
  <ul>
   <li><b>Small collections: use brute force.</b> At 20,000 vectors NumPy compared the question with all of them in {R["brute_ms"]} ms, faster than our plain-Python HNSW at ef 20 ({HN["20"]["ms"]} ms), because a matrix product runs as compiled code and our graph walk does not. Counting vectors compared is the fair measure between methods; wall time depends on the code. Compiled libraries such as hnswlib (Apache 2.0) and FAISS (MIT) run the same algorithms much faster, offline, on a CPU.</li>
   <li><b>Memory.</b> The 20,000 vectors take 5.1 MB as float32. The HNSW graph adds {R["hnsw_links"]:,} links, about 1.1 MB as 4-byte numbers; IVF adds one list number per vector. On a small board, IVF with 8-bit or 1-bit vectors (Lesson 52) fits where an HNSW graph over full vectors may not.</li>
   <li><b>Build time.</b> IVF took {R["ivf_build_s"]} s, HNSW {R["hnsw_build_s"]} s in Python on the course machine (an Intel Xeon at 2.10 GHz). On a board, build the index on a bigger machine and copy it over, as Lesson 22 did with model weights. A small board will be slower than these numbers; measure there.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: the index must know who is asking", body=f'''
  <p>In a shared system not everyone may read every document: maintenance logs for one squadron, personnel files for HR, a manual still under review. Lesson 52 showed that vectors leak their text, so the index itself must respect who may see what. Two ways to add the check:</p>
  <ul>
   <li><b>Filter after the search:</b> find the top ten, then drop those the user may not see. Simple, and wrong in two ways. In our test, with a quarter of the documents restricted, users got {AC["post_mean"]} results on average instead of ten, and for {AC["post_empty"]} of {AC["queries"]} questions they got none, because every near neighbour was restricted. And the system did touch restricted vectors on the user’s behalf ({AC["seen_restricted"]} per question), so a slip anywhere later, such as a log or a cache, leaks them.</li>
   <li><b>Filter before, or during, the search:</b> only allowed vectors take part. Every question got all {int(AC["pre_mean"])} results. Vector databases offer this as a metadata filter; the rule must come from the user’s identity in code, never from text the model wrote.</li>
  </ul>
  <p>The same applies to the language model: it must never be given restricted text and told not to repeat it. If text reaches the model, assume it can reach the user. Keep separate indexes when the rules are strict, and keep the index on the same side of an air gap as its documents.</p>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where vector indexes are used", body='''
  <ul>
   <li><b>Retrieval for language models:</b> the search step of RAG over manuals, tickets and code.</li>
   <li><b>Photo and video search:</b> find pictures like this one among millions, from image embeddings.</li>
   <li><b>Recommendation:</b> users and items as vectors; the nearest items are the suggestions.</li>
   <li><b>Robots and drones:</b> “have I been here before?” by comparing the current camera view with stored ones (place recognition), and the k-d trees and octrees that Lesson 48 used for obstacles.</li>
  </ul>
  <p>Two cautions. An index tuned for one recall can quietly drop to another when the data changes: rebuild or re-tune when the collection grows a lot, and keep measuring against brute force on a sample. And deleting from an HNSW graph is awkward; many systems mark items deleted and rebuild later, so “deleted” may not mean gone yet.</p>
'''))

ROUTE = [("Two indexes", "Sections 1–3 · why, IVF, HNSW", ["why", "ivf", "hnsw"]),
         ("What they rely on", "Sections 4–5 · structure in the data, the lab", ["data", "lab"]),
         ("Size and safety", "Sections 6–8, the quiz, then the notebook", ["edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["What does recall@10 measure for an index?", ["How long the index takes to answer one question", "How many of the true ten nearest it returned", "How many lists it has", "Its memory"], 1, "It compares the index with exact brute force.",
   ["That is speed.", None, "That is a setting.", "That is size."]],
  ["IVF opened one list and missed about one in six true neighbours. Why?", ["Because k-means had put almost every vector in the wrong list", "Some near neighbours sit just across a district border", "The question was not normalised", "The lists were empty"], 1, "Opening four lists caught 97%.",
   ["Most were filed well.", None, "All vectors were unit length.", "They held about 140 each."]],
 ],
 "q2": [
  ["HNSW reached 99.5% recall comparing how many of the 20,000 vectors?", ["About 19,000, almost all of them", "About 200, under 1%", "About 5,000", "Exactly 10"], 1, "194 at ef 20.",
   ["Far fewer.", None, "That is IVF at 32 lists.", "It must check more than it returns."]],
  ["On vectors with no structure both indexes failed. What should you do with a published recall figure?", ["Trust it, because recall does not depend on the data", "Measure on your own data against brute force", "Use more layers", "Use smaller vectors"], 1, "Work out the true top ten for a few hundred of your questions.",
   ["It depends a great deal.", None, "Layers did not save it.", "Unrelated."]],
 ],
 "final": [
  ["Why use an approximate index at all?", ["Because exact search gives worse answers than approximate", "Exact search reads every vector, too slow for millions", "Approximate search uses no memory", "It is needed for cosine"], 1, "A million vectors took 11.5 ms and 256 MB per question.",
   ["Exact is the reference.", None, "Indexes add memory.", "Cosine needs no index."]],
  ["How does IVF decide which vectors to compare?", ["It picks a random sample of the vectors for every question", "Those in the lists of the centres nearest the question", "All of them", "The most recently added"], 1, "k-means centres, then nprobe lists.",
   ["Not random.", None, "That is brute force.", "Not by time."]],
  ["What do the upper layers of HNSW do?", ["They store a second copy of every vector at full precision", "They let the search travel far in a few hops", "They hold the metadata", "They store deleted points"], 1, "Like motorways before local roads.",
   ["Fewer points, not copies.", None, "Metadata sits beside vectors.", "No."]],
  ["What does raising ef do?", ["It makes the graph use fewer links per point", "Keeps more candidates: more checks, fewer misses", "Deletes points", "Changes the vectors"], 1, "ef 10 gave 96%, ef 40 gave 99.9%.",
   ["That is M.", None, "No.", "No."]],
  ["At 20,000 vectors, what was fastest on the course machine?", ["Our plain-Python HNSW at a high ef setting", "Brute force with NumPy", "IVF with 32 lists", "None finished"], 1, "Compiled matrix code beats a Python graph walk at this size.",
   ["It was slower in wall time.", None, "Fast, but brute force was close and exact.", "All finished."]],
  ["About how much memory did the HNSW links add for 20,000 points?", ["About 1 KB", "About 1 MB", "About 1 GB", "Nothing"], 1, "279,124 links as 4-byte numbers.",
   ["Far more.", None, "Far less.", "Links must be stored."]],
  ["Why is filtering after the search a poor way to apply access rules?", ["Because it makes the search far slower than filtering first", "Users can get too few results, and restricted vectors were touched", "It is not possible", "It needs a GPU"], 1, "6.9 of 10 on average, and none for 45 of 200 questions.",
   ["Speed is not the problem.", None, "It is possible, and wrong.", "No."]],
  ["Where must the rule about who may see a document come from?", ["From the language model, which can judge each request", "From the user’s identity, checked in code", "From the question text", "From the vector"], 1, "Never from text a model wrote.",
   ["The model can be talked round.", None, "Anyone can type anything.", "Vectors carry no rights."]],
 ],
}

STEPSJS = r'''
const P=[[40,60],[90,40],[150,70],[210,40],[280,60],[350,45],[380,110],[320,140],[250,120],[180,140],[110,120],[60,150],[70,220],[140,210],[210,230],[280,210],[350,230],[370,290],[290,280],[200,290]];
const TOP=[1,4,8,13,17];const LINKS=[[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8],[8,9],[9,10],[10,11],[11,0],[11,12],[12,13],[13,14],[14,15],[15,16],[16,17],[17,18],[18,19],[19,14],[9,14],[8,15],[7,16],[2,9],[10,13]];
const TL=[[1,4],[4,8],[8,13],[13,17],[1,13],[4,17]];const Qp=[330,265];
const HS=[['Two layers','Grey: every point, linked to near neighbours. Blue: the few points that are also on the top layer.',''],
 ['Start at the top','Enter at a top-layer point and jump along top-layer links towards the question (star).','entry → 13 → 17'],
 ['Drop a layer','No top-layer neighbour of 17 is closer. Go down, starting from 17.','layer 1 → layer 0'],
 ['Greedy hops','On the bottom layer, look at 17’s neighbours: 18 and 16 are near. Keep the best ef candidates.','best = 18, 16, 17'],
 ['Stop','No neighbour of the best candidates is closer: return them. Only 8 of 20 points were compared.','return top k']];
function drawH(st){let h='';const d=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
 LINKS.forEach(([a,b])=>h+=`<line x1="${P[a][0]}" y1="${P[a][1]}" x2="${P[b][0]}" y2="${P[b][1]}" style="stroke:var(--line2);stroke-width:1.2"/>`);
 TL.forEach(([a,b])=>h+=`<line x1="${P[a][0]}" y1="${P[a][1]}" x2="${P[b][0]}" y2="${P[b][1]}" style="stroke:var(--acc);stroke-width:${st===1?3:1.5};opacity:${st>=2?0.35:0.9};stroke-dasharray:6 4"/>`);
 const seen=st>=4?[1,13,17,18,16,15,19,14]:st>=3?[1,13,17,18,16]:st>=1?[1,13,17]:[];
 P.forEach((p,i)=>{const top=TOP.includes(i),s=seen.includes(i);h+=`<circle cx="${p[0]}" cy="${p[1]}" r="${top?7:5}" style="fill:${s?'var(--hot)':top?'var(--acc)':'var(--mute)'}"/><text x="${p[0]+9}" y="${p[1]-7}" style="font:10px var(--f-mono);fill:var(--mute)">${i}</text>`});
 if(st>=1){[[1,13],[13,17]].forEach(([a,b])=>h+=`<line x1="${P[a][0]}" y1="${P[a][1]}" x2="${P[b][0]}" y2="${P[b][1]}" style="stroke:var(--hot);stroke-width:3"/>`)}
 if(st>=3){[[17,18],[17,16]].forEach(([a,b])=>h+=`<line x1="${P[a][0]}" y1="${P[a][1]}" x2="${P[b][0]}" y2="${P[b][1]}" style="stroke:var(--hot);stroke-width:3"/>`)}
 h+=`<text x="${Qp[0]}" y="${Qp[1]+6}" text-anchor="middle" style="font:22px var(--f-body);fill:var(--hot)">★</text>`;return h}
AM.stepper('hnswsteps',{steps:HS,draw:drawH});
'''

LABJS = r'''
const $=id=>document.getElementById(id);let seed=7;const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647};
const gauss=()=>{let u=0,v=0;while(!u)u=rnd();v=rnd();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)};
const N=600,C0=[];for(let i=0;i<14;i++)C0.push([40+rnd()*340,40+rnd()*340]);const PTS=[];for(let i=0;i<N;i++){const c=C0[i%14];PTS.push([c[0]+gauss()*28,c[1]+gauss()*28])}
const d2=(a,b)=>(a[0]-b[0])**2+(a[1]-b[1])**2;
let CEN=[];{CEN=PTS.filter((_,i)=>i%25===0).map(p=>p.slice());for(let it=0;it<15;it++){const S=CEN.map(()=>[0,0,0]);PTS.forEach(p=>{let b=0;CEN.forEach((c,j)=>{if(d2(p,c)<d2(p,CEN[b]))b=j});S[b][0]+=p[0];S[b][1]+=p[1];S[b][2]++});S.forEach((s,j)=>{if(s[2])CEN[j]=[s[0]/s[2],s[1]/s[2]]})}}
const LIST=PTS.map(p=>{let b=0;CEN.forEach((c,j)=>{if(d2(p,c)<d2(p,CEN[b]))b=j});return b});
const NB=PTS.map((p,i)=>PTS.map((q,j)=>[j,d2(p,q)]).filter(x=>x[0]!==i).sort((a,b)=>a[1]-b[1]).slice(0,6).map(x=>x[0]));
let Q=[300,120];const COL=['var(--acc)','var(--hot)','var(--ok)','var(--mute)'];
function run(){const way=$('xway').value,k=+$('xk').value;$('xko').textContent=k;const truth=PTS.map((p,i)=>[i,d2(p,Q)]).sort((a,b)=>a[1]-b[1]).slice(0,10).map(x=>x[0]);
 let comp=new Set(),res=[],h='',hops=[];
 if(way==='ivf'){const order=CEN.map((c,j)=>[j,d2(c,Q)]).sort((a,b)=>a[1]-b[1]).slice(0,k).map(x=>x[0]);PTS.forEach((p,i)=>{if(order.includes(LIST[i]))comp.add(i)});res=[...comp].sort((a,b)=>d2(PTS[a],Q)-d2(PTS[b],Q)).slice(0,10);
  PTS.forEach((p,i)=>h+=`<circle cx="${p[0]}" cy="${p[1]}" r="2.6" style="fill:${COL[LIST[i]%4]};opacity:${comp.has(i)?0.95:0.22}"/>`);CEN.forEach((c,j)=>h+=`<rect x="${c[0]-4}" y="${c[1]-4}" width="8" height="8" style="fill:none;stroke:var(--ink);stroke-width:${order.includes(j)?2:0.7}"/>`)}
 else{const ef=Math.max(k*3,10);let start=0;const vis=new Set([start]);let cand=[[d2(PTS[start],Q),start]],best=[[d2(PTS[start],Q),start]];comp.add(start);
  while(cand.length){cand.sort((a,b)=>a[0]-b[0]);const [dc,c]=cand.shift();best.sort((a,b)=>a[0]-b[0]);if(best.length>=ef&&dc>best[best.length-1][0])break;
   for(const n of NB[c]){if(vis.has(n))continue;vis.add(n);comp.add(n);const dn=d2(PTS[n],Q);if(best.length<ef||dn<best[best.length-1][0]){cand.push([dn,n]);best.push([dn,n]);hops.push([c,n]);best.sort((a,b)=>a[0]-b[0]);if(best.length>ef)best.pop()}}}
  res=best.slice(0,10).map(x=>x[1]);PTS.forEach((p,i)=>h+=`<circle cx="${p[0]}" cy="${p[1]}" r="2.6" style="fill:var(--mute);opacity:${comp.has(i)?0.95:0.22}"/>`);
  hops.forEach(([a,b])=>h+=`<line x1="${PTS[a][0]}" y1="${PTS[a][1]}" x2="${PTS[b][0]}" y2="${PTS[b][1]}" style="stroke:var(--acc);stroke-width:1;opacity:.6"/>`)}
 truth.forEach(i=>h+=`<circle cx="${PTS[i][0]}" cy="${PTS[i][1]}" r="6" style="fill:none;stroke:${res.includes(i)?'var(--ok)':'var(--bad)'};stroke-width:2"/>`);
 h+=`<text x="${Q[0]}" y="${Q[1]+7}" text-anchor="middle" style="font:22px var(--f-body);fill:var(--hot)">★</text>`;$('xplot').innerHTML=h;
 const hit=truth.filter(i=>res.includes(i)).length;$('xres').innerHTML=`<div><span>Points compared</span><b class="num">${comp.size} of ${N}</b></div><div><span>True ten found</span><b class="num">${hit} of 10</b></div><div><span>Missed (red rings)</span><b class="num">${10-hit}</b></div>`}
$('xplot').onclick=e=>{const r=$('xplot').getBoundingClientRect();Q=[(e.clientX-r.left)/r.width*420,(e.clientY-r.top)/r.height*420];run()};
$('xnew').onclick=()=>{Q=[40+rnd()*340,40+rnd()*340];run()};['xway','xk'].forEach(i=>$(i).oninput=run);run();
'''

LESSON = dict(
    num=53, slug="53-vector-indexes", stage=9, stage_name="Knowledge representation, ingestion and retrieval", concept="indexing",
    title="Vector databases and indexes (HNSW, IVF)", short="Vector indexes",
    lede="Find the nearest vectors among millions without comparing them all. You will build the two indexes behind most vector databases, IVF and HNSW, measure how few vectors they need to look at and what they miss, watch them fail on data with no structure, and put access rules inside the search.",
    minutes=50, needs="needs Lessons 11 and 52",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-53-vector-indexes.ipynb",
    nb_note="The whole notebook runs in the browser version; building the HNSW graph takes about half a minute on a laptop and a few minutes in the browser.",
    nb_intro="Now build it yourself: 20,000 test vectors and their exact neighbours, an IVF index, an HNSW graph, the recall tables, the same test on vectors with no structure, and access rules applied before and after the search.",
    keyterms=[("vector-index", "vector index"), ("approximate-nearest-neighbour", "approximate nearest neighbour"), ("ivf", "IVF"), ("hnsw", "HNSW"), ("vector-database", "vector database")],
    prev=("Lesson 52 · Embeddings", "Texts as vectors that point by meaning.", "../52-embeddings/"),
    next=("Lesson 54 · Hybrid retrieval", "BM25, vectors and fusion, measured together.", "../54-hybrid-retrieval/"),
    next_text="An index finds near vectors fast; it does not decide whether vectors were the right tool. Lesson 54 opens up BM25, combines it with vector search, adds a search-again step, and measures all of it on the course’s 60 questions.",
    read='Lin, Nogueira and Yates, <a href="https://arxiv.org/abs/2010.06467"><i>Pretrained Transformers for Text Ranking: BERT and Beyond</i></a> (free on arXiv), chapter 5, Learned Dense Representations for Ranking, section 5.2, Nearest Neighbor Search; then the HNSW paper itself, <a href="https://arxiv.org/abs/1603.09320">Malkov and Yashunin</a>, sections 3 and 4.',
)

CHEAT = dict(
    lede="IVF, HNSW, recall@10, what structure does, and access rules. Prints on one sheet.",
    key_aria="recall at ten is the number of the true ten nearest neighbours the index returned, divided by ten",
    key=[(None, "recall@10 = |index top 10 ∩ true top 10| ÷ 10", "Measure", "against brute force"), ("Settings", "IVF: nprobe · HNSW: M, ef", "Tune", "more checking, fewer misses")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#vector-index">vector index</a> skips most vectors. <a href="../../../glossary/#ivf">IVF</a> files them in k-means districts and opens a few; <a href="../../../glossary/#hnsw">HNSW</a> hops through a layered graph of neighbours. Both need structure in the data; check recall on yours.</p>'),
     dict(h="20,000 × 64, structured", body='<table><tr><td>IVF 1 list</td><td class="eq">295 compared, 0.84</td></tr><tr><td>IVF 4 lists</td><td class="eq">744, 0.97</td></tr><tr><td>HNSW ef 10</td><td class="eq">146, 0.96</td></tr><tr><td>HNSW ef 20</td><td class="eq">194, 0.995</td></tr><tr><td>no structure, HNSW ef 160</td><td class="eq">1,776, 0.78</td></tr></table>'),
     dict(h="Brute force, NumPy", body='<table><tr><td>20,000</td><td class="eq">0.37 ms</td></tr><tr><td>100,000</td><td class="eq">0.87 ms</td></tr><tr><td>1,000,000</td><td class="eq">11.5 ms, 256 MB</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Small collection: brute force.</li><li>Recall depends on your data.</li><li>Filter by rights before the search.</li><li>Deleted may not mean gone.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>C, lab = kmeans(X, nlist); lists = [np.where(lab == j)[0] for j in range(nlist)]   # IVF\nids = np.concatenate([lists[j] for j in np.argsort(-(C @ q))[:nprobe]])\ntop = ids[np.argsort(-(X[ids] @ q))[:10]]</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab; "
          "the HNSW cell is the slow one.")

IDX = open(os.path.join(HERE, "l53_idx_ref.py"), encoding="utf-8").read()
C1 = '''import numpy as np, time, math, heapq
rng = np.random.default_rng(53); N, d, nc = 20000, 64, 200
# vectors with few real directions, as real embeddings have: a 12-number hidden position in 200 loose groups, spread into 64 numbers
lat = 12; cent = 2.0 * rng.standard_normal((nc, lat)); lab = rng.integers(0, nc, N + 200)
Z = cent[lab] + rng.standard_normal((N + 200, lat)); A = rng.standard_normal((lat, d))
P = Z @ A + 0.5 * rng.standard_normal((N + 200, d)); P /= np.linalg.norm(P, axis=1, keepdims=True)
X, Qv = P[:N].astype(np.float32), P[N:].astype(np.float32)          # 20,000 vectors and 200 questions
truth = [set(np.argsort(-(X @ q))[:10]) for q in Qv]                # exact answers by brute force
t = time.perf_counter()
for q in Qv: np.argsort(-(X @ q))[:10]
print(f"brute force: {(time.perf_counter() - t) / len(Qv) * 1000:.2f} ms per question over {N:,} vectors")'''
C2 = IDX.split("class HNSW")[0].split('"""', 2)[2].strip() + '''

ivf = IVF(X, 141)
for npb in (1, 2, 4, 8, 16, 32):
    rec, comp = [], []
    for q, tr in zip(Qv, truth):
        ids, c = ivf.search(q, 10, npb); rec.append(len(tr & set(ids)) / 10); comp.append(c)
    print(f"IVF, {npb:2d} lists: compared {np.mean(comp):6.0f} vectors, recall@10 {np.mean(rec):.3f}")'''
C3 = "class HNSW" + IDX.split("class HNSW")[1].rstrip() + '''

t = time.perf_counter(); h = HNSW(X, M=8, efc=64); print(f"built in {time.perf_counter() - t:.1f} s, {sum(len(l) for ls in h.links for l in ls):,} links, {h.top + 1} layers")
for ef in (10, 20, 40, 80, 160):
    rec, comp = [], []
    for q, tr in zip(Qv, truth):
        ids, c = h.search(q, 10, ef); rec.append(len(tr & set(ids)) / 10); comp.append(c)
    print(f"HNSW, ef {ef:3d}: compared {np.mean(comp):6.0f} vectors, recall@10 {np.mean(rec):.3f}")'''
C4 = '''# the same test on vectors with no structure: random in all 64 directions
rng2 = np.random.default_rng(53); cent2 = rng2.standard_normal((nc, d)); lab2 = rng2.integers(0, nc, N + 200)
P2 = cent2[lab2] + 2.0 * rng2.standard_normal((N + 200, d)); P2 /= np.linalg.norm(P2, axis=1, keepdims=True)
X2, Q2 = P2[:N].astype(np.float32), P2[N:].astype(np.float32); truth2 = [set(np.argsort(-(X2 @ q))[:10]) for q in Q2]
ivf2 = IVF(X2, 141)
for npb in (4, 32):
    rec = [len(tr & set(ivf2.search(q, 10, npb)[0])) / 10 for q, tr in zip(Q2, truth2)]
    print(f"no structure, IVF {npb:2d} lists: recall@10 {np.mean(rec):.3f}")

# security corner: a quarter of the groups belong to a restricted team
restricted = set(range(0, nc, 4)); allowed = np.array([lab[i] not in restricted for i in range(N)])
after, before, empty = [], [], 0
for q in Qv:
    ids, _ = ivf.search(q, 10, 8); keep = [i for i in ids if allowed[i]]; after.append(len(keep)); empty += not keep
    cand = np.concatenate([ivf.lists[j] for j in np.argsort(-(ivf.C @ q))[:8]]); before.append(min(10, int(allowed[cand].sum())))
print(f"filter after the search: {np.mean(after):.1f} results on average, none at all for {empty} of {len(Qv)} questions")
print(f"filter before the search: {np.mean(before):.1f} results on average")'''

NOTEBOOK = [
 ("md", "## 1. Test vectors and their exact neighbours"),
 ("code", C1),
 ("md", "## 2. IVF: k-means districts"),
 ("code", C2),
 ("md", "## 3. HNSW: a layered graph of neighbours\n\nThe slow cell: building the graph is plain Python."),
 ("code", C3),
 ("md", "## 4. Data with no structure, and access rules"),
 ("code", C4),
 ("md", "## Try changing this\n\n- Build HNSW with M = 4 and M = 16. How do recall, comparisons and build time change?\n- Use 50 IVF lists instead of 141. What happens at one list opened?\n- Make the hidden position 4 numbers instead of 12, then 40. How does recall change?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l53_yt.py"))

F = "../lessons/53-vector-indexes/"
TERMS = [
 dict(id="vector-index", name="Vector index", also="ANN index", defn="A data structure that finds the vectors nearest a query while comparing only a small share of them.",
      phys="HNSW found 99.5% of the true ten neighbours among 20,000 vectors after comparing 194.", first=(F + "#why", "Lesson 53 · 1 Why an index"), rel=["hnsw", "ivf", "approximate-nearest-neighbour"]),
 dict(id="approximate-nearest-neighbour", name="Approximate nearest-neighbour search", also="ANN search", defn="Finding vectors close to a query quickly, accepting that a few of the truly nearest may be missed; judged by recall against exact search.",
      phys="IVF opening one district out of 141 missed about one true neighbour in six.", first=(F + "#why", "Lesson 53 · 1 Why an index"), rel=["vector-index", "k-nearest-neighbours"]),
 dict(id="ivf", name="Inverted-file index", also="IVF", defn="A vector index that groups vectors around k-means centres and, for each query, compares only the vectors in the few nearest groups.",
      phys="Opening 4 of 141 groups caught 97% of the true neighbours while comparing under 4% of the vectors.", first=(F + "#ivf", "Lesson 53 · 2 IVF"), rel=["vector-index", "k-means"]),
 dict(id="hnsw", name="Hierarchical navigable small world", also="HNSW", defn="A vector index that links each vector to near neighbours in layers of a graph and searches by greedy hops from the sparse top layer down.",
      phys="On 20,000 vectors it reached 99.5% recall comparing under 1% of them.", first=(F + "#hnsw", "Lesson 53 · 3 HNSW"), rel=["vector-index", "approximate-nearest-neighbour"]),
 dict(id="vector-database", name="Vector database", also="vector store", defn="A store for vectors with their text and metadata that offers fast nearest-neighbour search, updates, saving to disk and filters such as who may read each item.",
      phys="Filtering by rights after the search left users 6.9 of 10 results; filtering before it, all 10.", first=(F + "#why", "Lesson 53 · 1 Why an index"), rel=["vector-index"]),
]
