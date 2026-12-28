"""Paper walk-through · From Local to Global: A Graph RAG Approach to Query-Focused Summarization (Edge, Trinh, Cheng and others,
Microsoft Research; arXiv 2404.16130, v1 24 April 2024, v2 19 February 2025), with Lesson 59.
Read in arXiv HTML v2: sections 1 Introduction, 2 Background, 3 Methods (3.1 GraphRAG Workflow, 3.2 Global Sensemaking Question Generation,
3.3 Criteria), 4 Analysis, 5 Results, 6 Discussion, 7 Conclusion. 600-token chunks with 100-token overlap; LLM extracts entities, relationships
and claims; Leiden hierarchy; community summaries; map-reduce answers. Two datasets in the 1-million-token range (podcast transcripts, news
articles); 125 questions per dataset (5 users x 5 tasks x 5 questions); LLM judge on comprehensiveness, diversity, empowerment, directness.
Win rates over vector RAG (SS): comprehensiveness 72-83% podcast, 72-80% news; diversity 75-82% podcast, 62-71% news. C0 context about 2.6%
(podcast) and 2.3% (news) of TS's tokens: over 97% fewer. gpt-4-turbo for indexing. Limitations: two corpora, fabrication rates not measured.
Re-implementation (course machine, networkx 3.7, p59_ref.py after l59_ref.py C1-C2; results p59_results.json): Louvain at resolution 1 (C0,
10 communities) and 3 (C1, 31), extractive summaries (5 hubs with the first sentence of each definition); global question "What are the main
topics of this course?": SS 957 words, 3 of 8 stages, 41 entities; C0 1,088 words, 8 of 8, 49; C1 3,087 words, 8 of 8, 142; TS 72,705 words,
8 of 8, 302."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import quizbox
from lessons import s9common as K

HERE = os.path.dirname(__file__)
R = json.load(open(os.path.join(HERE, "p59_results.json")))
G = "../../glossary/#"
L59 = "../../lessons/59-knowledge-graphs/"
RW = R["rows"]

S = []
S.append(dict(id="problem", toc="The problem", h2="The problem in 2024", body=f'''
  <p>RAG answers a question from the few passages that search returns (<a href="{L59}">Lesson 59</a> and Lessons 51 to 55). That works when the answer sits in a few places. It fails for what the authors call <b>global sensemaking</b> questions about a whole collection: “What are the main themes in this archive?”. No five passages contain the themes of a million words, and a model’s context cannot hold them all.</p>
  <p>The paper, by Darren Edge, Ha Trinh, Newman Cheng and colleagues at Microsoft Research, proposes to read the whole collection once, ahead of time, into a knowledge graph, group the graph into communities, and summarise each community. A global question is then answered from the summaries, not the passages.</p>
  <h3>How to read it</h3>
  <p>Read the abstract and section 1, then section 3.1 for the workflow (its figure shows every step). Section 3.2 explains how the test questions were made and 3.3 the judging criteria; section 5 gives the results and section 6.1 the limits of the evaluation, which are worth reading closely.</p>
'''))

S.append(dict(id="method", toc="The method", h2="Section 3.1: the workflow", body='''
  <ol>
   <li><b>Chunks.</b> The text is split into chunks of 600 tokens with 100 tokens of overlap.</li>
   <li><b>Extraction.</b> A language model reads each chunk and lists the entities, the relationships between them, and claims, each with a short description (Lesson 58’s three steps, done by a model).</li>
   <li><b>The graph.</b> Instances of the same entity or relation from many chunks are merged; their descriptions are summarised into one.</li>
   <li><b>Communities.</b> The Leiden method splits the graph into a hierarchy: C0 is the root level with the fewest, biggest communities, down to C3 with the most, smallest ones.</li>
   <li><b>Community summaries.</b> The model writes a report for each community from its entities, relations and claims, adding the most prominent edges first (those whose two ends have the most links) until the context is full.</li>
   <li><b>Answering.</b> For a question, each community summary at the chosen level gives a partial answer with a helpfulness score from 0 to 100 (map); answers scoring 0 are dropped and the most helpful are combined into the final answer (reduce).</li>
  </ol>
  <p>Steps 1 to 5 happen once, when documents arrive; only step 6 runs per question.</p>
'''))

S.append(dict(id="results", toc="Results", h2="Sections 4 and 5: how it was judged, and what it achieved", body='''
  <ul>
   <li><b>Data and questions.</b> Two collections in the million-token range: podcast transcripts and news articles. A model invented 125 global questions per collection, by imagining 5 users with 5 tasks each and 5 questions per task.</li>
   <li><b>Judging.</b> A language model compared pairs of answers on comprehensiveness, diversity, empowerment and directness (directness as a control: it should favour short answers).</li>
   <li><b>Against vector RAG</b> (“SS”, semantic search that fills the context with retrieved chunks), the graph approaches won on comprehensiveness 72–83% of the time on the podcasts and 72–80% on the news, and on diversity 75–82% and 62–71%.</li>
   <li><b>Cost.</b> Against “TS”, the same map-reduce applied straight to the source texts, the root-level summaries (C0) needed about 2.6% (podcasts) and 2.3% (news) of the tokens per question: over 97% fewer, while keeping most of the gain over vector RAG. Indexing used gpt-4-turbo.</li>
   <li><b>Limits the authors state:</b> only two collections, judged by a model, and fabrication (made-up content) was not measured.</li>
  </ul>
  <p>The open-source implementation is MIT-licensed, and its README warns that indexing “can be an expensive operation”. Its documentation says it was built and tested with OpenAI models, and that other models are supported through the LiteLLM library if they can return structured output to a JSON schema; it names Ollama only as a way to proxy model calls and warns of frequent malformed responses with such setups. So running it on an air-gapped network with an open-weight model is possible but untested ground: try it on a small collection first.</p>
'''))

S.append(dict(id="reimpl", toc="Our re-implementation", h2="Re-implemented on the course, without a model", body=f'''
  <p>We cannot call a language model in this course’s notebooks, so the re-implementation keeps the structure and replaces each model call with something extractive. The graph is Lesson 59’s (glossary entities, curated and co-occurrence edges). Communities come from Louvain at two resolutions, standing in for two Leiden levels: C0 with {R["levels"]["C0"]["n"]} communities and C1 with {R["levels"]["C1"]["n"]}. Each community’s “summary” is its five best-connected entities, each with the first sentence of its glossary definition. One of them:</p>
  <blockquote><p>{R["example"]}</p></blockquote>
  <p>The global question: “What are the main topics of this course?” The fair answer is the eight stages of Lessons 1 to 50. We measure what each approach would put in front of a model: how many words, how many of the eight stages it touches, and how many distinct entities.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>approach</th><th>words read</th><th>stages covered</th><th>entities</th></tr></thead><tbody>
   {"".join(f'<tr><td>{k}</td><td class="num">{v["words"]:,}</td><td class="num">{v["stages"]} of 8</td><td class="num">{v["entities"]}</td></tr>' for k, v in RW.items())}
  </tbody></table></div>
  <p>Search was given the C0 summaries’ budget: results were added in order until the next chunk would pass 1,088 words, so it read 957. Those chunks came from three stages: words like “main” and “topics” pulled up the reinforcement-learning lessons. The C0 summaries touched all eight stages in {RW["C0: top-level summaries"]["words"]:,} words, {RW["C0: top-level summaries"]["words"] / R["corpus"] * 100:.1f}% of what reading every chunk costs. That is the paper’s central claim, reproduced at toy size: for a whole-collection question, a few summaries of the right groups beat many passages, at a small fraction of the cost of reading everything.</p>
  <p>For the reduce step we ranked the ten partial answers by community size, our own simple choice; the paper instead has the model give each partial answer a helpfulness score and keeps the most helpful. Ours gives this “answer”:</p>
  <ul>{"".join(f'<li>{p["theme"]} ({p["weight"]} entities, mostly Stage {p["stage"]})</li>' for p in R["answer"])}</ul>
  <p>Read it critically, as section 6.1 asks. It covers the course, but “Work (physics)” leads the largest theme only because the everyday word “work” matches that entry everywhere (a linking error from <a href="../../lessons/58-information-extraction/">Lesson 58</a> carried into the graph), and nothing here checks that a summary is faithful to the text. A real model writes better summaries, and can also invent things in them; measure both.</p>
  {quizbox("q1")}
'''))

ROUTE = [("The paper’s question", "Section 1 · the problem and how to read it", ["problem"]),
         ("The method and results", "Sections 2–3 · the workflow, how it was judged", ["method", "results"]),
         ("Our test", "Section 4, the quiz, then the notebook", ["reimpl", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["What is a global sensemaking question?", ["A question whose answer is one exact fact in one passage of one single document", "A question about a whole collection, such as its main themes", "A question in another language", "A question about maps"], 1, "Search cannot cover a million words in five passages.",
   ["That is a local question.", None, "No.", "No."]],
  ["In our test, why did search cover only 3 of 8 stages?", ["Because search was given far fewer words to read than the summaries were", "The question’s words matched a few lessons, not the course as a whole", "The chunks were too long", "A bug"], 1, "Similar word budgets: 957 words against 1,088.",
   ["The budgets were similar.", None, "Not the reason.", "It did what search does."]],
 ],
 "final": [
  ["Which steps of GraphRAG run once, ahead of any question?", ["Only the final answers to the expected questions are computed in advance, once", "Chunking, extraction, the graph, communities and their summaries", "None", "Only chunking"], 1, "Only map-reduce runs per question.",
   ["Answers need the question.", None, "Five steps run once.", "More than that."]],
  ["What do C0 and C3 mean?", ["The cheapest and the most expensive language models the paper tried", "The root level of communities (fewest) and the lowest level (most)", "Chunk sizes", "Two datasets"], 1, "A Leiden hierarchy.",
   ["One model was used.", None, "Chunks were 600 tokens.", "Podcasts and news."]],
  ["How were the answers judged?", ["By the people who had written the podcasts and the news articles", "By a language model comparing pairs of answers on set criteria", "By exact match", "By recall@10"], 1, "Comprehensiveness, diversity, empowerment, directness.",
   ["No human panel.", None, "No reference answers.", "Not a retrieval metric."]],
  ["How many fewer tokens did C0 need per question than map-reduce over the texts?", ["About 10% fewer", "Over 97% fewer", "None", "Twice as many"], 1, "About 2.6% and 2.3% of TS’s tokens.",
   ["Far fewer.", None, "Far fewer.", "Fewer, not more."]],
  ["What does our re-implementation use instead of a language model?", ["A smaller open-weight language model that runs on the course machine’s CPU instead", "Extractive summaries: top entities with the first sentence of each definition", "Nothing", "Human summaries"], 1, "Structure kept, model calls replaced.",
   ["No model at all.", None, "Something extractive.", "No."]],
  ["Why does “Work (physics)” lead the biggest theme?", ["Because work is the single most important idea taught anywhere in the whole course", "The everyday word “work” matches that entry everywhere: a linking error", "Physics comes first", "Chance"], 1, "Extraction errors flow into the graph and its summaries.",
   ["It is not.", None, "No.", "It is systematic."]],
  ["Which limitation do the authors themselves state?", ["That the method only works for collections written in English", "Fabrication in the answers was not measured", "It needs no index", "It was tested on fifty collections"], 1, "Also: only two corpora.",
   ["Not stated.", None, "It needs a big index.", "Two."]],
  ["Our C0 summaries covered 8 of 8 stages in how much of the reading cost of every chunk?", ["About 50.0%", "About 1.5%", "100%", "About 25.0%"], 1, "1,088 of 72,705 words.",
   ["Far less.", None, "Far less.", "Far less."]],
 ],
}

NB_TOP = ("This notebook rebuilds the paper’s pipeline at toy size on the course, with extractive summaries in place of a language model. It uses NumPy and networkx; "
          "in the browser lab the first cell installs networkx and fetches the course text.")
LREF = open(os.path.join(HERE, "l59_ref.py"), encoding="utf-8").read()
REF = open(os.path.join(HERE, "p59_ref.py"), encoding="utf-8").read()
def part(src, n):
    a = src.index(f"# ---- C{n}"); b = src.find("# ---- C", a + 5); s = src[a:b if b > 0 else None]
    return s.split("\n", 1)[1].rstrip()
C1 = K.LOAD + "\n" + K.TOKENS + "\n" + K.CHUNKERS + "\n" + K.BM25 + "\n" + K.EVAL + "\n" + part(LREF, 1) + "\n" + part(LREF, 2)
NOTEBOOK = [
 ("md", "## 1. The course graph from Lesson 59"),
 ("code", C1),
 ("md", "## 2. Two levels of communities, and a summary of each"),
 ("code", part(REF, 2)),
 ("md", "## 3. A global question four ways: search, C0, C1, every chunk"),
 ("code", part(REF, 3)),
 ("md", "## 4. Map, then reduce"),
 ("code", part(REF, 4)),
 ("md", "## Try changing this\n\n- Ask a narrower global question, “What does the course say about uncertainty?”, and rank the summaries by their similarity to it before reducing.\n- Give search four times the budget. How many stages does it reach?\n- Leave “Work (physics)” out of the dictionary and rebuild. Which entity leads the largest theme now?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "p59_yt.py"))

LESSON = dict(
    num=59, slug="graphrag", stage=9, stage_name="Knowledge representation, ingestion and retrieval", concept="kg",
    title="From Local to Global: A Graph RAG Approach to Query-Focused Summarization (2024)", short="GraphRAG",
    lede="Microsoft’s 2024 paper on answering questions about a whole collection: build a graph once, summarise its communities, and answer from the summaries with map-reduce. Read it section by section, then rebuild the pipeline on the course without a model and test it on one global question.",
    minutes=25, needs="read after Lesson 59",
    sections=S, route=ROUTE, quiz=QUIZ, js=[],
    notebook="paper-graphrag.ipynb",
    nb_note="This notebook uses NumPy and networkx, so it runs in the browser lab or anywhere else; it fetches the course text on first run.",
    nb_intro="Rebuild the pipeline at toy size: the course graph, communities at two levels, extractive summaries, a global question answered four ways, and map-reduce.",
    keyterms=[("graphrag", "GraphRAG"), ("community-detection", "community detection")],
    prev=None,
    next=("Lesson 59 · Knowledge graphs and GraphRAG", "Back to the lesson this paper belongs to.", L59),
    next_text="Back to Lesson 59, or on to the Stage 9 project.",
    read='Edge, Trinh, Cheng and others, <a href="https://arxiv.org/abs/2404.16130">From Local to Global: A Graph RAG Approach to Query-Focused Summarization</a> (arXiv 2404.16130). Free to read.',
)
TERMS = []
