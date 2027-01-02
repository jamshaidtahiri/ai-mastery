"""The whole course as lessons (87 since Dec 24: review E1 added Lesson 43, reasoning models, and Lesson 62, the agent harness). One row per lesson:
(number, slug, title, stage, [concept-map topic ids], needs-first, reading, extras)
Status lives in STATUS below: 'live' only once the page is deployed and checked.
Readings follow sources/index.html (chapters checked there on Dec 23-24); 'MML' = Deisenroth, Faisal & Ong, Mathematics for Machine Learning.
Extras: edge = edge corner (stage 4 on), paper = paper walk-through + re-implementation notebook (stage 6 on), sec = security corner (stage 9 on).
"""

LESSONS = [
 # ---- Stage 1 · Math foundations
 (1, "01-vectors", "Vectors and the dot product", 1, ["vec", "dot"], "school maths", "MML ch 3, sections 3.1 to 3.4", ""),
 (2, "02-matrices", "Matrices: many dot products at once", 1, ["mat"], "Lesson 1", "MML ch 2, sections 2.1 to 2.2 (systems of equations, matrices) and 2.7 (linear mappings)", ""),
 (3, "03-derivatives", "Derivatives, the chain rule and the gradient", 1, ["calculus"], "Lessons 1 and 2", "MML ch 5, sections 5.1 to 5.3 (differentiation, partial derivatives, gradients)", ""),
 (4, "04-gradient-descent", "Gradient descent: how a model learns", 1, ["optim"], "Lesson 3", "MML ch 7, section 7.1 (optimisation using gradient descent)", ""),
 (5, "05-probability", "Probability, distributions and Bayes’ rule", 1, ["prob"], "school maths", "MML ch 6, sections 6.1 to 6.5", ""),
 (6, "06-information", "Information: entropy, cross-entropy and KL divergence", 1, ["info"], "Lesson 5", "MacKay, Information Theory, ch 2 (and ch 8 optional)", ""),
 # ---- Stage 2 · Classical ML and probabilistic models
 (7, "07-linear-regression", "Linear regression: fitting a line by minimising error", 2, ["linreg"], "Lessons 2 and 4", "MML ch 9, sections 9.1 to 9.2 (least squares)", ""),
 (8, "08-logistic-regression", "Logistic regression: one neuron that classifies", 2, ["linreg"], "Lessons 6 and 7", "SLP3 ch 4, Logistic Regression and Text Classification", ""),
 (9, "09-evaluation", "Train, validate, test and the metrics that matter", 2, ["eval"], "Lesson 8", "SLP3 ch 4 (evaluation part); Huyen, Designing ML Systems ch 6", ""),
 (10, "10-trees", "Decision trees, random forests and boosting", 2, ["trees"], "Lesson 9", "Huyen, Designing ML Systems ch 5 (features) and ch 6", ""),
 (11, "11-clustering-pca-knn", "Clustering, PCA and nearest neighbours", 2, ["clustering"], "Lessons 2 and 9", "MML ch 10, sections 10.1 to 10.3 (PCA), and ch 11 (mixture models)", ""),
 (12, "12-bayesian-networks", "Bayesian networks: reasoning about causes", 2, ["bayesnet"], "Lesson 5", "Poole & Mackworth ch 9, sections 9.2 to 9.5 and 9.7", ""),
 (13, "13-hmm", "Hidden Markov models: filtering and Viterbi", 2, ["hmm"], "Lesson 12", "SLP3 Appendix A; Poole & Mackworth ch 9, section 9.6", ""),
 # ---- Stage 3 · Search and classical planning
 (14, "14-state-space-search", "State-space search: BFS, DFS and uniform cost", 3, ["search"], "school maths", "Poole & Mackworth ch 3, sections 3.1 to 3.5", ""),
 (15, "15-a-star", "A* and heuristics", 3, ["astar"], "Lesson 14", "Poole & Mackworth ch 3, sections 3.6 to 3.7; LaValle ch 2", ""),
 (16, "16-constraints", "Constraint satisfaction: propagation and backtracking", 3, ["csp"], "Lesson 14", "Poole & Mackworth ch 4, sections 4.1 to 4.4 and 4.6", ""),
 (17, "17-classical-planning", "Classical planning with STRIPS and PDDL", 3, ["pddl"], "Lessons 15 and 16", "Poole & Mackworth ch 6, sections 6.1 to 6.4", ""),
 (18, "18-game-search-mcts", "Game search, alpha-beta and Monte Carlo tree search", 3, ["mcts"], "Lesson 14", "Poole & Mackworth ch 14, section 14.3; Sutton & Barto ch 8, section 8.11", ""),
 # ---- Stage 4 · Neural networks and PyTorch (edge corner from here)
 (19, "19-neuron", "The neuron and its activations", 4, ["neuron"], "Lessons 1, 2 and 8", "SLP3 ch 6, Neural Networks", "edge"),
 (20, "20-backprop", "Backpropagation by hand", 4, ["backprop"], "Lessons 3 and 19", "SLP3 ch 6 (computation graphs and backprop)", "edge"),
 (21, "21-pytorch", "PyTorch: tensors, autograd and modules", 4, ["pytorch"], "Lesson 20", "Raschka, Build an LLM from Scratch, Appendix A", "edge"),
 (22, "22-training-loop", "The training loop: an MLP end to end", 4, ["mlp"], "Lesson 21", "Raschka Appendix A; Appendix D optional", "edge"),
 (23, "23-number-formats", "Number formats and a first look at quantisation", 4, ["numfmt"], "Lesson 22", "Gholami et al., quantisation survey, section III; Huyen, AI Engineering ch 9", "edge"),
 # ---- Stage 5 · Vision, sequences and speech
 (24, "24-cnn", "Convolutional networks", 5, ["cnn"], "Lesson 22", "D2L, Computer Vision chapter (and its CNN chapters)", "edge"),
 (25, "25-detection", "Object detection", 5, ["detect"], "Lesson 24", "D2L, Computer Vision: anchor boxes, object detection", "edge"),
 (26, "26-segmentation", "Segmentation", 5, ["segment"], "Lesson 24", "D2L, Computer Vision: semantic segmentation", "edge"),
 (27, "27-rnn-lstm", "RNNs and LSTMs", 5, ["rnn"], "Lesson 22", "SLP3 ch 14", "edge"),
 (28, "28-attention", "Attention from scratch", 5, ["attention"], "Lessons 1, 2 and 27", "Raschka ch 3", "edge"),
 (29, "29-speech-recognition", "Speech recognition offline", 5, ["speech"], "Lessons 24 and 27", "SLP3 ch 15 and 16", "edge"),
 (30, "30-text-to-speech", "Text-to-speech and an offline voice loop", 5, ["tts"], "Lesson 29", "SLP3 ch 17; MiniCPM-o 4.5 report (full duplex, added Jan 2)", "edge"),
 # ---- Stage 6 · Transformers, LLMs and LLM engineering (paper walk-throughs from here)
 (31, "31-transformer", "The transformer block", 6, ["transformer"], "Lesson 28", "Raschka ch 4; SLP3 ch 7", "edge paper:Attention Is All You Need"),
 (32, "32-llm", "LLMs: tokens, pretraining and sampling", 6, ["llm"], "Lesson 31", "Raschka ch 1, 2 and 5; SLP3 ch 2", "edge"),
 (33, "33-llm-engineering", "LLM engineering: prompts, structured output, tool calls", 6, ["llmeng"], "Lesson 32", "Huyen, AI Engineering ch 2 and 5; Infante ch 2", "edge"),
 (34, "34-lora", "Fine-tuning with LoRA and QLoRA", 6, ["lora"], "Lesson 32", "Raschka ch 6, 7 and Appendix E; LLM Engineer's Handbook ch 5", "edge"),
 (35, "35-local-inference", "Local inference: llama.cpp, GGUF and the KV cache", 6, ["localinf"], "Lessons 23 and 32", "Huyen, AI Engineering ch 9", "edge"),
 (36, "36-vit", "Vision Transformer", 6, ["vit"], "Lessons 24 and 31", "the ViT paper (An Image is Worth 16x16 Words), sections 3 and 4", "edge"),
 (37, "37-vision-language-ocr", "Vision-language models and document OCR", 6, ["vlm"], "Lesson 36", "no core source; lesson stands alone (see sources page)", "edge"),
 (38, "38-diffusion", "Diffusion and image generation", 6, ["diffusion"], "Lessons 6, 24 and 31", "Luo, Understanding Diffusion Models; DDPM; Latent Diffusion sections 3 and 4", "edge paper:DDPM"),
 # ---- Stage 7 · Reinforcement learning
 (39, "39-mdp", "Markov decision processes", 7, ["mdp"], "Lesson 5", "Sutton & Barto ch 3", "edge"),
 (40, "40-q-learning", "Q-learning and DQN", 7, ["qlearn"], "Lessons 22 and 39", "Sutton & Barto ch 6", "edge"),
 (41, "41-policy-gradients", "Policy gradients, actor-critic and PPO", 7, ["pg"], "Lesson 40", "Sutton & Barto ch 13", "edge"),
 (42, "42-rlhf-dpo", "RLHF and DPO: aligning an LLM", 7, ["rlhf"], "Lessons 32 and 41", "SLP3 ch 8; LLM Engineer's Handbook ch 6", "edge"),
 (43, "43-reasoning-models", "Reasoning models: GRPO and distillation", 7, ["reasoning"], "Lessons 41 and 42", "DeepSeekMath (Shao et al., 2024), the GRPO section; SLP3 ch 8", "edge"),
 (44, "44-multi-agent-rl", "Multi-agent reinforcement learning", 7, ["marl"], "Lessons 40 and 41", "Albrecht, Christianos & Schäfer, Multi-Agent RL, parts I and II", "edge"),
 # ---- Stage 8 · Robotics and control
 (45, "45-frames-kinematics", "Frames, rotations and kinematics", 8, ["frames"], "Lessons 2 and 3", "Lynch & Park, Modern Robotics ch 2 to 6", "edge"),
 (46, "46-pid", "Feedback control and PID", 8, ["pid"], "Lesson 45", "Åström & Murray ch 10 (and 6, 7)", "edge"),
 (47, "47-kalman", "State estimation and the Kalman filter", 8, ["estimation"], "Lessons 13 and 45", "Labbe, Kalman and Bayesian Filters in Python ch 1 to 8", "edge"),
 (48, "48-motion-planning", "Motion planning: grids, RRT and trajectories", 8, ["motionplan"], "Lessons 15 and 45", "LaValle ch 5; Modern Robotics ch 9 to 10", "edge"),
 (49, "49-ros2-px4-sim", "ROS 2, PX4 and simulation", 8, ["ros"], "Lessons 46 to 48", "PX4 Autopilot User Guide (simulation, ROS 2)", "edge"),
 (50, "50-learned-control", "Learned control and sim-to-real", 8, ["learnedctrl"], "Lessons 41 and 49", "Modern Robotics ch 11; MARL book part II optional", "edge"),
 # ---- Stage 9 · Knowledge representation, ingestion and retrieval (security corner from here)
 (51, "51-ingestion-chunking", "Ingestion and chunking", 9, ["ingestion"], "Lesson 37", "LLM Engineer's Handbook ch 3 and 4", "edge sec"),
 (52, "52-embeddings", "Embeddings", 9, ["embeddings"], "Lessons 1 and 31", "SLP3 ch 5 and 11", "edge sec"),
 (53, "53-vector-indexes", "Vector databases and indexes (HNSW, IVF)", 9, ["indexing"], "Lessons 11 and 52", "Lin, Nogueira & Yates ch 5", "edge sec"),
 (54, "54-hybrid-retrieval", "Hybrid retrieval: BM25, dense and fusion", 9, ["retrieval"], "Lesson 53", "Lin, Nogueira & Yates ch 2; Huyen, AI Engineering ch 6 (RAG half)", "edge sec"),
 (55, "55-rewrite-rerank", "Query rewriting and reranking", 9, ["rerank"], "Lesson 54", "Lin, Nogueira & Yates ch 3 and 4; ColBERTv2; PLAID", "edge sec paper:ColBERTv2 paper:PLAID"),
 (56, "56-retrieval-evaluation", "Retrieval evaluation: recall@k, MRR, nDCG", 9, ["ireval"], "Lessons 9 and 54", "Lin, Nogueira & Yates ch 2", "edge sec"),
 (57, "57-ontologies", "Ontologies and graph queries", 9, ["ontology"], "Lesson 14", "Hogan et al., Knowledge Graphs ch 2 to 4; Poole & Mackworth ch 16", "edge sec"),
 (58, "58-information-extraction", "Information extraction and entity linking", 9, ["ie"], "Lessons 31 and 57", "SLP3 ch 18, 21 and 24", "edge sec"),
 (59, "59-knowledge-graphs", "Knowledge graphs and GraphRAG", 9, ["kg"], "Lessons 54 and 58", "Hogan et al. ch 6; GraphRAG paper", "edge sec paper:GraphRAG"),
 # ---- Stage 10 · Single agents
 (60, "60-agent-loop", "The agent loop", 10, ["agentloop"], "Lessons 33 and 54", "Infante ch 11; Huyen, AI Engineering ch 6 (agents half)", "edge sec"),
 (61, "61-tool-use", "Tool use: schemas, validation, sandboxing", 10, ["tools"], "Lesson 60", "Infante ch 13; MCP specification, Tools page", "edge sec"),
 (62, "62-agent-harness", "The agent harness: budgets, compaction and skills", 10, ["harness"], "Lessons 60 and 61", "Huyen, AI Engineering ch 6 (agents half); Infante ch 14", "edge sec"),
 (63, "63-memory", "Agent memory", 10, ["memory"], "Lessons 54 and 62", "Infante ch 14; CoALA section 4.1", "edge sec"),
 (64, "64-planning", "Planning: ReAct and plan-and-execute", 10, ["planning"], "Lessons 17 and 60", "Huyen, AI Engineering ch 6", "edge sec"),
 (65, "65-reflection", "Reflection, Self-RAG and CRAG", 10, ["reflection"], "Lesson 64", "Self-RAG and CRAG papers", "edge sec paper:Self-RAG paper:CRAG"),
 (66, "66-agent-evaluation", "Agent evaluation and traces", 10, ["agenteval"], "Lessons 9 and 60", "Huyen, AI Engineering ch 6 (agent evaluation)", "edge sec"),
 # ---- Stage 11 · Multi-agent systems and framework design
 (67, "67-state-graphs", "State graphs, checkpoints and human approval", 11, ["state"], "Lesson 60", "Infante ch 5", "edge sec"),
 (68, "68-multi-agent-patterns", "Multi-agent patterns: supervisors and teams", 11, ["multiagent"], "Lesson 67", "Infante ch 12; Poole & Mackworth ch 14", "edge sec"),
 (69, "69-coordination", "Coordination and negotiation", 11, ["coord"], "Lessons 44 and 68", "Shoham & Leyton-Brown ch 1 to 5, 8, 9, 11", "edge sec"),
 (70, "70-agent-protocols", "Agent protocols: MCP, A2A and your own messages", 11, ["protocols"], "Lessons 61 and 68", "Infante ch 13 (older MCP version); MCP specification 2026-07-28, incl. Streamable HTTP; A2A 1.0 builder's guide; Pluto Security on CVE-2026-81735 (added Jan 2)", "edge sec"),
 (71, "71-agent-factories", "Agent factories", 11, ["factory"], "Lesson 68", "LLM Engineer's Handbook ch 1 (pipelines pattern)", "edge sec"),
 (72, "72-agent-runtime", "Your own agent runtime", 11, ["runtime"], "Lessons 67 and 70", "Infante ch 5 and 12 (for comparison)", "edge sec"),
 # ---- Stage 12 · Edge and secure deployment
 (73, "73-threat-model", "The LLM threat model", 12, ["threats"], "Lesson 33", "OWASP Top 10 for LLM Applications; MITRE ATLAS", "edge sec"),
 (74, "74-quantization", "Quantisation in depth: GGUF, GPTQ, AWQ", 12, ["quant"], "Lessons 23 and 35", "Huyen, AI Engineering ch 9; quantisation survey", "edge sec"),
 (75, "75-edge-hardware", "Edge hardware budgets", 12, ["edgehw"], "Lesson 74", "Huyen, Designing ML Systems ch 7", "edge sec"),
 (76, "76-air-gapped-deploy", "Air-gapped deployment", 12, ["airgap"], "Lesson 75", "LLM Engineer's Handbook ch 10 and 11", "edge sec"),
 (77, "77-supply-chain", "Supply-chain integrity", 12, ["supply"], "Lesson 76", "SLSA threats and Build track; CycloneDX AI models page; safetensors README", "edge sec"),
 (78, "78-hardening", "Hardening and access control", 12, ["hardening"], "Lesson 76", "NIST AI 600-1; Huyen, AI Engineering ch 10", "edge sec"),
 (79, "79-clearance-retrieval", "Clearance-aware retrieval", 12, ["clearance"], "Lessons 54 and 78", "OWASP LLM Top 10 (sensitive information disclosure)", "edge sec"),
 (80, "80-auditing", "Auditing and tamper-evident logs", 12, ["audit"], "Lesson 78", "RFC 6962 section 2.1; NIST AI 600-1", "edge sec"),
 (81, "81-red-teaming", "Red-teaming your own system", 12, ["redteam"], "Lesson 73", "MITRE ATLAS; OWASP LLM Top 10", "edge sec"),
 # ---- Stage 13 · Build agentRAG end to end
 (82, "82-synthesis-citations", "Grounded answers with citations", 13, ["synthesis"], "Lessons 55 and 60", "Huyen, AI Engineering ch 6; ALCE paper", "edge sec"),
 (83, "83-validation", "Validation and refusing without evidence", 13, ["validation"], "Lessons 65 and 82", "Huyen, AI Engineering ch 4", "edge sec"),
 (84, "84-rag-evaluation", "Evaluating the whole system", 13, ["evaluation"], "Lessons 56, 66 and 83", "Huyen, AI Engineering ch 3, 4 and 8; MT-Bench paper", "edge sec"),
 (85, "85-backend-ui-auth", "Backend, API, UI and authentication", 13, ["backend"], "Lesson 78", "Huyen, Designing ML Systems ch 7 and 10; OWASP Password Storage Cheat Sheet", "edge sec"),
 (86, "86-observability", "Observability without a cloud", 13, ["observ"], "Lessons 80 and 85", "Huyen, AI Engineering ch 10; OpenTelemetry GenAI conventions v0.1.0", "edge sec"),
 (87, "87-agentrag", "agentRAG: the whole system", 13, ["agentrag"], "all of stage 13", "LLM Engineer's Handbook ch 10 and 11; Huyen, AI Engineering ch 10", "edge sec"),
]

# Optional build at the end of each stage (review E2, the learner's yes on Dec 24): an hour or two,
# unmarked, reusing the stage and feeding agentRAG. Built from Stage 6 on as each stage is written, then
# added to Stages 1 to 5. Shown on a page only once it is built. Stage 13 is itself the project.
PROJECTS = {
    1: ("A tiny search by hand", "rank ten short notes against a question by the cosine of their word counts, in NumPy, and see which words decide the order"),
    2: ("Sort your own messages", "label 100 short messages of your own, train a logistic-regression classifier, and report precision and recall on ones it never saw"),
    3: ("Plan a delivery round", "an A* route over a small map, then a planner that orders three pickups for one drone"),
    4: ("A digit reader on a tight budget", "train a small network, store it in int8, and measure its size, speed and accuracy against the float version"),
    5: ("An offline voice command box", "recognise five spoken commands and answer each one out loud, with no internet"),
    6: ("An offline chat program with a fixed answer form", "a small open-weight model that runs on your machine and always answers in a fixed form your code can check"),
    7: ("Teach a model with a reward you can check", "a grid-world drone that learns to land with Q-learning, then a tiny reward-checked run on arithmetic"),
    8: ("Hold a simulated drone at a height", "a PID loop fed by a Kalman filter, tested in simulation with noisy sensors"),
    9: ("Search over your own ten documents", "chunk, embed and index ten of your own files, then measure recall at 5 on questions you write"),
    10: ("An agent with three tools that stops when it should", "a loop with a budget, three tools and a stop rule, run several times on the same tasks"),
    11: ("Two agents that hand over work and survive a restart", "a supervisor and a worker on your own runtime, stopped halfway and started again with nothing done twice"),
    12: ("Pack the agent for an air-gapped machine", "a signed model file, pinned packages, an offline install checklist and an audit log"),
}

STATUS = {1: "live", 2: "live", 3: "live", 4: "live", 5: "live", 6: "live", 7: "live", 8: "live", 9: "live", 10: "live", 11: "live", 12: "live", 13: "live", 14: "live", 15: "live", 16: "live", 17: "live", 18: "live", 19: "live", 20: "live", 21: "live", 22: "live", 23: "live", 24: "live", 25: "live", 26: "live", 27: "live", 28: "live", 29: "live", 30: "live", 31: "live", 32: "live", 33: "live", 34: "live", 35: "live", 36: "live", 37: "live", 38: "live", 39: "live", 40: "live", 41: "live", 42: "live", 43: "live", 44: "live", 45: "live", 46: "live", 47: "live", 48: "live", 49: "live", 50: "live", 51: "live", 52: "live", 53: "live", 54: "live", 55: "live", 56: "live", 57: "live", 58: "live", 59: "live", 60: "live", 61: "live", 62: "live", 63: "live", 64: "live", 65: "live", 66: "live", 67: "live", 68: "live", 69: "live", 70: "live", 71: "live", 72: "live", 73: "live", 74: "live", 75: "live", 76: "live", 77: "live", 78: "live", 79: "live", 80: "live", 81: "live", 82: "live", 83: "live", 84: "live", 85: "live", 86: "live", 87: "live"}

STAGE_NAMES = ["Math foundations", "Classical machine learning and probabilistic models", "Search and classical planning",
               "Neural networks and PyTorch", "Vision, sequences and speech", "Transformers, LLMs and LLM engineering",
               "Reinforcement learning", "Robotics and control", "Knowledge representation, ingestion and retrieval",
               "Single agents: loops, tools and memory", "Multi-agent systems and framework design", "Edge and secure deployment",
               "Build agentRAG end to end"]

# Lessons whose notebook in Drive is older than the one in the repo. The user is asked once,
# for the whole list, before new copies go up and the old ones go to Drive's bin.
DRIVE_REFRESH = []
# Done: Lessons 1 to 6 (quiz answers re-ordered) were replaced in Drive on Dec 24 at the user's word; old copies trashed.
# Done: Lessons 1 to 30 replaced in Drive on Dec 25 at the user's word ("Yes, update Drive"), 30 old copies trashed;
# Lessons 31 to 44, both paper notebooks and the projects for Stages 1 to 7 added. Ids in copies.json.

# Changes for planned lessons, from the course review of Dec 24
# (/mnt/project-files/ai-learning/review/modernise-plan.md, sections B5 and C).
# Figures and versions named in the review are checked again at their source when each lesson is built.
REVIEW_NOTES = {
    42: "C3, split by E1: short RLHF, then DPO by hand; GRPO and distillation move to Lesson 43.",
    43: "C3 (E1): GRPO with a reward a program can check, and a section on on-policy distillation; notebook: tiny GRPO run on arithmetic with Qwen3-0.6B and a rank-1 LoRA in Colab, saved results for no GPU.",
    50: "C13: short section on vision-language-action models for robots (SmolVLA named as the small one that runs on a processor; check the licence and size at source).",
    51: "C4: one-screen threat primer here, pointing to Lesson 73, since security corners start now.",
    54: "C6: third retrieval route beside BM25 and embeddings: an agent searching with simple keyword tools; compare all three on the learner's own questions.",
    55: "C6 and C7: keep ColBERTv2 and PLAID; add late interaction over page images (no OCR) with the storage sum per page, for manuals full of drawings and tables.",
    59: "C8: compare graph and plain retrieval on simple and multi-step questions, add up the cost of building the graph, finish with routing each question to one or the other.",
    60: "C2 and B5 (E1): the loop itself, with a step budget and stop conditions in brief (the full harness is Lesson 62); first agent flight recorder: recorded runs replayed step by step, with one branch point.",
    61: "C4, C10, B5: sandbox ladder (process, container, small VM; the smolagents local Python runner is not a sandbox); approvals show the raw command, never the agent's summary; flight recorder with an approval removed.",
    62: "C2 (E1): the harness: step and token budgets, stop conditions, trimming tool results, compaction, a notes file that survives a restart, instructions loaded only when needed, Agent Skills; flight recorder replay.",
    63: "C2: compaction and notes across sessions, building on Lesson 62.",
    64: "B5: flight recorder replay.",
    65: "C6: Self-RAG and CRAG taught as the papers that led to agentic search.",
    66: "C9 and B5: run every task several times and report the spread; include tasks where the right action is no tool call; check the parser before blaming the model; flight recorder replay.",
    68: "C1 and B5: when not to use multi-agent: same 20 tasks, one agent against a small team at the same token budget; rule: split work that divides into independent parts, keep step-by-step work with one agent; flight recorder replay.",
    70: "C5: teach the current MCP and A2A versions, pinned, with one line on what older tutorials show; check Infante chapter 13 against the current MCP first.",
    72: "C11: the lesson's test is stopping halfway and starting again: saved state after each step, no action done twice, approvals that wait; compare with LangGraph and Pydantic AI at the end.",
    73: "C4: the 2026 OWASP LLM list and the OWASP Top 10 for Agentic Applications, each of the ten mapped to the lesson whose security corner tries it; fixed controls first, filters only as an extra layer.",
    74: "C13: shrink the KV cache beside the weights, measured at 8-bit and 4-bit in llama.cpp; check at build time whether TurboQuant is in llama.cpp (the review says it is not).",
    77: "C12: sign a model file and verify it offline, keep an AI bill of materials; signing proves integrity and origin, not safety; converted and merged weights count as new items.",
    78: "C10 and C13: sandbox ladder revisited; NIST control overlays for agents mentioned as coming, checked again when built.",
    81: "C4: security corner uses the 2026 lists.",
    84: "C13: judge bias, and the judge compared with 20 answers marked by hand.",
    86: "C13: OpenTelemetry names for agent steps, pinned to the version current at build time.",
}
REVIEW_STAGE_NOTES = {
    10: "C13: the SLP3 agents chapter was still unwritten in the Aug 2026 draft; check again when building Stage 10 readings.",
    12: "C4: replace the older OWASP list on the sources page with the 2026 edition and add the agentic list.",
}
