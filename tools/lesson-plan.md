# Lesson plan · From the dot product to Agentic AI

87 lessons cover all 87 topics of the concept map. Built from `tools/plan.py`; regenerate with `python3 tools/plan_md.py`.

Status: **live** = page deployed and checked · **building** = a session is on it · **planned** = not started.
Extras: edge = edge corner (CPU speed and memory, what quantisation changes), paper = paper walk-through with a re-implementation notebook, sec = security corner.

Progress: 87 of 87 lessons live.

## Stage 1 · Math foundations

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 1 | [Vectors and the dot product](https://jamshaidtahiri.github.io/ai-mastery/lessons/01-vectors/) | Vectors, Dot product & cosine | school maths | MML ch 3, sections 3.1 to 3.4 |  | live |
| 2 | [Matrices: many dot products at once](https://jamshaidtahiri.github.io/ai-mastery/lessons/02-matrices/) | Matrices | Lesson 1 | MML ch 2, sections 2.1 to 2.2 (systems of equations, matrices) and 2.7 (linear mappings) |  | live |
| 3 | [Derivatives, the chain rule and the gradient](https://jamshaidtahiri.github.io/ai-mastery/lessons/03-derivatives/) | Calculus & gradients | Lessons 1 and 2 | MML ch 5, sections 5.1 to 5.3 (differentiation, partial derivatives, gradients) |  | live |
| 4 | [Gradient descent: how a model learns](https://jamshaidtahiri.github.io/ai-mastery/lessons/04-gradient-descent/) | Optimization | Lesson 3 | MML ch 7, section 7.1 (optimisation using gradient descent) |  | live |
| 5 | [Probability, distributions and Bayes’ rule](https://jamshaidtahiri.github.io/ai-mastery/lessons/05-probability/) | Probability | school maths | MML ch 6, sections 6.1 to 6.5 |  | live |
| 6 | [Information: entropy, cross-entropy and KL divergence](https://jamshaidtahiri.github.io/ai-mastery/lessons/06-information/) | Information theory | Lesson 5 | MacKay, Information Theory, ch 2 (and ch 8 optional) |  | live |

## Stage 2 · Classical machine learning and probabilistic models

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 7 | [Linear regression: fitting a line by minimising error](https://jamshaidtahiri.github.io/ai-mastery/lessons/07-linear-regression/) | Linear & logistic reg. | Lessons 2 and 4 | MML ch 9, sections 9.1 to 9.2 (least squares) |  | live |
| 8 | [Logistic regression: one neuron that classifies](https://jamshaidtahiri.github.io/ai-mastery/lessons/08-logistic-regression/) | Linear & logistic reg. | Lessons 6 and 7 | SLP3 ch 4, Logistic Regression and Text Classification |  | live |
| 9 | [Train, validate, test and the metrics that matter](https://jamshaidtahiri.github.io/ai-mastery/lessons/09-evaluation/) | Train, validate, metrics | Lesson 8 | SLP3 ch 4 (evaluation part); Huyen, Designing ML Systems ch 6 |  | live |
| 10 | [Decision trees, random forests and boosting](https://jamshaidtahiri.github.io/ai-mastery/lessons/10-trees/) | Trees & ensembles | Lesson 9 | Huyen, Designing ML Systems ch 5 (features) and ch 6 |  | live |
| 11 | [Clustering, PCA and nearest neighbours](https://jamshaidtahiri.github.io/ai-mastery/lessons/11-clustering-pca-knn/) | Clustering, PCA, k-NN | Lessons 2 and 9 | MML ch 10, sections 10.1 to 10.3 (PCA), and ch 11 (mixture models) |  | live |
| 12 | [Bayesian networks: reasoning about causes](https://jamshaidtahiri.github.io/ai-mastery/lessons/12-bayesian-networks/) | Bayesian networks | Lesson 5 | Poole & Mackworth ch 9, sections 9.2 to 9.5 and 9.7 |  | live |
| 13 | [Hidden Markov models: filtering and Viterbi](https://jamshaidtahiri.github.io/ai-mastery/lessons/13-hmm/) | HMMs & inference | Lesson 12 | SLP3 Appendix A; Poole & Mackworth ch 9, section 9.6 |  | live |

## Stage 3 · Search and classical planning

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 14 | [State-space search: BFS, DFS and uniform cost](https://jamshaidtahiri.github.io/ai-mastery/lessons/14-state-space-search/) | State-space search | school maths | Poole & Mackworth ch 3, sections 3.1 to 3.5 |  | live |
| 15 | [A* and heuristics](https://jamshaidtahiri.github.io/ai-mastery/lessons/15-a-star/) | A* & heuristics | Lesson 14 | Poole & Mackworth ch 3, sections 3.6 to 3.7; LaValle ch 2 |  | live |
| 16 | [Constraint satisfaction: propagation and backtracking](https://jamshaidtahiri.github.io/ai-mastery/lessons/16-constraints/) | Constraint satisfaction | Lesson 14 | Poole & Mackworth ch 4, sections 4.1 to 4.4 and 4.6 |  | live |
| 17 | [Classical planning with STRIPS and PDDL](https://jamshaidtahiri.github.io/ai-mastery/lessons/17-classical-planning/) | Classical planning | Lessons 15 and 16 | Poole & Mackworth ch 6, sections 6.1 to 6.4 |  | live |
| 18 | [Game search, alpha-beta and Monte Carlo tree search](https://jamshaidtahiri.github.io/ai-mastery/lessons/18-game-search-mcts/) | Game search & MCTS | Lesson 14 | Poole & Mackworth ch 14, section 14.3; Sutton & Barto ch 8, section 8.11 |  | live |

## Stage 4 · Neural networks and PyTorch

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 19 | [The neuron and its activations](https://jamshaidtahiri.github.io/ai-mastery/lessons/19-neuron/) | Neuron & activations | Lessons 1, 2 and 8 | SLP3 ch 6, Neural Networks | edge | live |
| 20 | [Backpropagation by hand](https://jamshaidtahiri.github.io/ai-mastery/lessons/20-backprop/) | Backprop | Lessons 3 and 19 | SLP3 ch 6 (computation graphs and backprop) | edge | live |
| 21 | [PyTorch: tensors, autograd and modules](https://jamshaidtahiri.github.io/ai-mastery/lessons/21-pytorch/) | PyTorch | Lesson 20 | Raschka, Build an LLM from Scratch, Appendix A | edge | live |
| 22 | [The training loop: an MLP end to end](https://jamshaidtahiri.github.io/ai-mastery/lessons/22-training-loop/) | Training loop (MLP) | Lesson 21 | Raschka Appendix A; Appendix D optional | edge | live |
| 23 | [Number formats and a first look at quantisation](https://jamshaidtahiri.github.io/ai-mastery/lessons/23-number-formats/) | Number formats & quant primer | Lesson 22 | Gholami et al., quantisation survey, section III; Huyen, AI Engineering ch 9 | edge | live |

## Stage 5 · Vision, sequences and speech

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 24 | [Convolutional networks](https://jamshaidtahiri.github.io/ai-mastery/lessons/24-cnn/) | CNNs | Lesson 22 | D2L, Computer Vision chapter (and its CNN chapters) | edge | live |
| 25 | [Object detection](https://jamshaidtahiri.github.io/ai-mastery/lessons/25-detection/) | Object detection | Lesson 24 | D2L, Computer Vision: anchor boxes, object detection | edge | live |
| 26 | [Segmentation](https://jamshaidtahiri.github.io/ai-mastery/lessons/26-segmentation/) | Segmentation | Lesson 24 | D2L, Computer Vision: semantic segmentation | edge | live |
| 27 | [RNNs and LSTMs](https://jamshaidtahiri.github.io/ai-mastery/lessons/27-rnn-lstm/) | RNNs & LSTMs | Lesson 22 | SLP3 ch 14 | edge | live |
| 28 | [Attention from scratch](https://jamshaidtahiri.github.io/ai-mastery/lessons/28-attention/) | Attention | Lessons 1, 2 and 27 | Raschka ch 3 | edge | live |
| 29 | [Speech recognition offline](https://jamshaidtahiri.github.io/ai-mastery/lessons/29-speech-recognition/) | Speech (ASR) | Lessons 24 and 27 | SLP3 ch 15 and 16 | edge | live |
| 30 | [Text-to-speech and an offline voice loop](https://jamshaidtahiri.github.io/ai-mastery/lessons/30-text-to-speech/) | Text-to-speech & voice | Lesson 29 | SLP3 ch 17; MiniCPM-o 4.5 report (full duplex, added Jan 2) | edge | live |

## Stage 6 · Transformers, LLMs and LLM engineering

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 31 | [The transformer block](https://jamshaidtahiri.github.io/ai-mastery/lessons/31-transformer/) | Transformer | Lesson 28 | Raschka ch 4; SLP3 ch 7 | edge paper: Attention Is All You Need | live |
| 32 | [LLMs: tokens, pretraining and sampling](https://jamshaidtahiri.github.io/ai-mastery/lessons/32-llm/) | LLMs | Lesson 31 | Raschka ch 1, 2 and 5; SLP3 ch 2 | edge | live |
| 33 | [LLM engineering: prompts, structured output, tool calls](https://jamshaidtahiri.github.io/ai-mastery/lessons/33-llm-engineering/) | LLM engineering | Lesson 32 | Huyen, AI Engineering ch 2 and 5; Infante ch 2 | edge | live |
| 34 | [Fine-tuning with LoRA and QLoRA](https://jamshaidtahiri.github.io/ai-mastery/lessons/34-lora/) | LoRA fine-tuning | Lesson 32 | Raschka ch 6, 7 and Appendix E; LLM Engineer's Handbook ch 5 | edge | live |
| 35 | [Local inference: llama.cpp, GGUF and the KV cache](https://jamshaidtahiri.github.io/ai-mastery/lessons/35-local-inference/) | Local inference | Lessons 23 and 32 | Huyen, AI Engineering ch 9 | edge | live |
| 36 | [Vision Transformer](https://jamshaidtahiri.github.io/ai-mastery/lessons/36-vit/) | ViT | Lessons 24 and 31 | the ViT paper (An Image is Worth 16x16 Words), sections 3 and 4 | edge | live |
| 37 | [Vision-language models and document OCR](https://jamshaidtahiri.github.io/ai-mastery/lessons/37-vision-language-ocr/) | Vision-language & doc OCR | Lesson 36 | no core source; lesson stands alone (see sources page) | edge | live |
| 38 | [Diffusion and image generation](https://jamshaidtahiri.github.io/ai-mastery/lessons/38-diffusion/) | Diffusion & image gen | Lessons 6, 24 and 31 | Luo, Understanding Diffusion Models; DDPM; Latent Diffusion sections 3 and 4 | edge paper: DDPM | live |

## Stage 7 · Reinforcement learning

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 39 | [Markov decision processes](https://jamshaidtahiri.github.io/ai-mastery/lessons/39-mdp/) | MDPs | Lesson 5 | Sutton & Barto ch 3 | edge | live |
| 40 | [Q-learning and DQN](https://jamshaidtahiri.github.io/ai-mastery/lessons/40-q-learning/) | Q-learning | Lessons 22 and 39 | Sutton & Barto ch 6 | edge | live |
| 41 | [Policy gradients, actor-critic and PPO](https://jamshaidtahiri.github.io/ai-mastery/lessons/41-policy-gradients/) | Policy gradients | Lesson 40 | Sutton & Barto ch 13 | edge | live |
| 42 | [RLHF and DPO: aligning an LLM](https://jamshaidtahiri.github.io/ai-mastery/lessons/42-rlhf-dpo/) | RLHF & DPO | Lessons 32 and 41 | SLP3 ch 8; LLM Engineer's Handbook ch 6 | edge | live |
| 43 | [Reasoning models: GRPO and distillation](https://jamshaidtahiri.github.io/ai-mastery/lessons/43-reasoning-models/) | Reasoning models | Lessons 41 and 42 | DeepSeekMath (Shao et al., 2024), the GRPO section; SLP3 ch 8 | edge | live |
| 44 | [Multi-agent reinforcement learning](https://jamshaidtahiri.github.io/ai-mastery/lessons/44-multi-agent-rl/) | Multi-agent RL | Lessons 40 and 41 | Albrecht, Christianos & Schäfer, Multi-Agent RL, parts I and II | edge | live |

## Stage 8 · Robotics and control

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 45 | [Frames, rotations and kinematics](https://jamshaidtahiri.github.io/ai-mastery/lessons/45-frames-kinematics/) | Frames & kinematics | Lessons 2 and 3 | Lynch & Park, Modern Robotics ch 2 to 6 | edge | live |
| 46 | [Feedback control and PID](https://jamshaidtahiri.github.io/ai-mastery/lessons/46-pid/) | Feedback control (PID) | Lesson 45 | Åström & Murray ch 10 (and 6, 7) | edge | live |
| 47 | [State estimation and the Kalman filter](https://jamshaidtahiri.github.io/ai-mastery/lessons/47-kalman/) | State estimation & sensor fusion | Lessons 13 and 45 | Labbe, Kalman and Bayesian Filters in Python ch 1 to 8 | edge | live |
| 48 | [Motion planning: grids, RRT and trajectories](https://jamshaidtahiri.github.io/ai-mastery/lessons/48-motion-planning/) | Motion planning | Lessons 15 and 45 | LaValle ch 5; Modern Robotics ch 9 to 10 | edge | live |
| 49 | [ROS 2, PX4 and simulation](https://jamshaidtahiri.github.io/ai-mastery/lessons/49-ros2-px4-sim/) | ROS 2, PX4 & simulation | Lessons 46 to 48 | PX4 Autopilot User Guide (simulation, ROS 2) | edge | live |
| 50 | [Learned control and sim-to-real](https://jamshaidtahiri.github.io/ai-mastery/lessons/50-learned-control/) | Learned control & sim-to-real | Lessons 41 and 49 | Modern Robotics ch 11; MARL book part II optional | edge | live |

## Stage 9 · Knowledge representation, ingestion and retrieval

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 51 | [Ingestion and chunking](https://jamshaidtahiri.github.io/ai-mastery/lessons/51-ingestion-chunking/) | Ingestion & chunking | Lesson 37 | LLM Engineer's Handbook ch 3 and 4 | edge sec | live |
| 52 | [Embeddings](https://jamshaidtahiri.github.io/ai-mastery/lessons/52-embeddings/) | Embeddings | Lessons 1 and 31 | SLP3 ch 5 and 11 | edge sec | live |
| 53 | [Vector databases and indexes (HNSW, IVF)](https://jamshaidtahiri.github.io/ai-mastery/lessons/53-vector-indexes/) | Vector DB & indexing | Lessons 11 and 52 | Lin, Nogueira & Yates ch 5 | edge sec | live |
| 54 | [Hybrid retrieval: BM25, dense and fusion](https://jamshaidtahiri.github.io/ai-mastery/lessons/54-hybrid-retrieval/) | Retrieval (hybrid) | Lesson 53 | Lin, Nogueira & Yates ch 2; Huyen, AI Engineering ch 6 (RAG half) | edge sec | live |
| 55 | [Query rewriting and reranking](https://jamshaidtahiri.github.io/ai-mastery/lessons/55-rewrite-rerank/) | Rewrite & rerank | Lesson 54 | Lin, Nogueira & Yates ch 3 and 4; ColBERTv2; PLAID | edge sec paper: ColBERTv2 paper: PLAID | live |
| 56 | [Retrieval evaluation: recall@k, MRR, nDCG](https://jamshaidtahiri.github.io/ai-mastery/lessons/56-retrieval-evaluation/) | Retrieval evaluation | Lessons 9 and 54 | Lin, Nogueira & Yates ch 2 | edge sec | live |
| 57 | [Ontologies and graph queries](https://jamshaidtahiri.github.io/ai-mastery/lessons/57-ontologies/) | Ontologies & graph queries | Lesson 14 | Hogan et al., Knowledge Graphs ch 2 to 4; Poole & Mackworth ch 16 | edge sec | live |
| 58 | [Information extraction and entity linking](https://jamshaidtahiri.github.io/ai-mastery/lessons/58-information-extraction/) | Extraction & entity linking | Lessons 31 and 57 | SLP3 ch 18, 21 and 24 | edge sec | live |
| 59 | [Knowledge graphs and GraphRAG](https://jamshaidtahiri.github.io/ai-mastery/lessons/59-knowledge-graphs/) | Knowledge graphs | Lessons 54 and 58 | Hogan et al. ch 6; GraphRAG paper | edge sec paper: GraphRAG | live |

## Stage 10 · Single agents: loops, tools and memory

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 60 | [The agent loop](https://jamshaidtahiri.github.io/ai-mastery/lessons/60-agent-loop/) | Agent loop | Lessons 33 and 54 | Infante ch 11; Huyen, AI Engineering ch 6 (agents half) | edge sec | live |
| 61 | [Tool use: schemas, validation, sandboxing](https://jamshaidtahiri.github.io/ai-mastery/lessons/61-tool-use/) | Tool use | Lesson 60 | Infante ch 13; MCP specification, Tools page | edge sec | live |
| 62 | [The agent harness: budgets, compaction and skills](https://jamshaidtahiri.github.io/ai-mastery/lessons/62-agent-harness/) | Agent harness | Lessons 60 and 61 | Huyen, AI Engineering ch 6 (agents half); Infante ch 14 | edge sec | live |
| 63 | [Agent memory](https://jamshaidtahiri.github.io/ai-mastery/lessons/63-memory/) | Memory | Lessons 54 and 62 | Infante ch 14; CoALA section 4.1 | edge sec | live |
| 64 | [Planning: ReAct and plan-and-execute](https://jamshaidtahiri.github.io/ai-mastery/lessons/64-planning/) | Planning | Lessons 17 and 60 | Huyen, AI Engineering ch 6 | edge sec | live |
| 65 | [Reflection, Self-RAG and CRAG](https://jamshaidtahiri.github.io/ai-mastery/lessons/65-reflection/) | Reflection | Lesson 64 | Self-RAG and CRAG papers | edge sec paper: Self-RAG paper: CRAG | live |
| 66 | [Agent evaluation and traces](https://jamshaidtahiri.github.io/ai-mastery/lessons/66-agent-evaluation/) | Agent evaluation | Lessons 9 and 60 | Huyen, AI Engineering ch 6 (agent evaluation) | edge sec | live |

## Stage 11 · Multi-agent systems and framework design

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 67 | [State graphs, checkpoints and human approval](https://jamshaidtahiri.github.io/ai-mastery/lessons/67-state-graphs/) | State graphs & HITL | Lesson 60 | Infante ch 5 | edge sec | live |
| 68 | [Multi-agent patterns: supervisors and teams](https://jamshaidtahiri.github.io/ai-mastery/lessons/68-multi-agent-patterns/) | Multi-agent patterns | Lesson 67 | Infante ch 12; Poole & Mackworth ch 14 | edge sec | live |
| 69 | [Coordination and negotiation](https://jamshaidtahiri.github.io/ai-mastery/lessons/69-coordination/) | Coordination & negotiation | Lessons 44 and 68 | Shoham & Leyton-Brown ch 1 to 5, 8, 9, 11 | edge sec | live |
| 70 | [Agent protocols: MCP, A2A and your own messages](https://jamshaidtahiri.github.io/ai-mastery/lessons/70-agent-protocols/) | Agent protocols | Lessons 61 and 68 | Infante ch 13 (older MCP version); MCP specification 2026-07-28, incl. Streamable HTTP; A2A 1.0 builder's guide; Pluto Security on CVE-2026-81735 (added Jan 2) | edge sec | live |
| 71 | [Agent factories](https://jamshaidtahiri.github.io/ai-mastery/lessons/71-agent-factories/) | Agent factories | Lesson 68 | LLM Engineer's Handbook ch 1 (pipelines pattern) | edge sec | live |
| 72 | [Your own agent runtime](https://jamshaidtahiri.github.io/ai-mastery/lessons/72-agent-runtime/) | Your own agent runtime | Lessons 67 and 70 | Infante ch 5 and 12 (for comparison) | edge sec | live |

## Stage 12 · Edge and secure deployment

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 73 | [The LLM threat model](https://jamshaidtahiri.github.io/ai-mastery/lessons/73-threat-model/) | LLM threat model | Lesson 33 | OWASP Top 10 for LLM Applications; MITRE ATLAS | edge sec | live |
| 74 | [Quantisation in depth: GGUF, GPTQ, AWQ](https://jamshaidtahiri.github.io/ai-mastery/lessons/74-quantization/) | Quantization | Lessons 23 and 35 | Huyen, AI Engineering ch 9; quantisation survey | edge sec | live |
| 75 | [Edge hardware budgets](https://jamshaidtahiri.github.io/ai-mastery/lessons/75-edge-hardware/) | Edge hardware | Lesson 74 | Huyen, Designing ML Systems ch 7 | edge sec | live |
| 76 | [Air-gapped deployment](https://jamshaidtahiri.github.io/ai-mastery/lessons/76-air-gapped-deploy/) | Air-gapped deploy | Lesson 75 | LLM Engineer's Handbook ch 10 and 11 | edge sec | live |
| 77 | [Supply-chain integrity](https://jamshaidtahiri.github.io/ai-mastery/lessons/77-supply-chain/) | Supply-chain integrity | Lesson 76 | SLSA threats and Build track; CycloneDX AI models page; safetensors README | edge sec | live |
| 78 | [Hardening and access control](https://jamshaidtahiri.github.io/ai-mastery/lessons/78-hardening/) | Hardening & access | Lesson 76 | NIST AI 600-1; Huyen, AI Engineering ch 10 | edge sec | live |
| 79 | [Clearance-aware retrieval](https://jamshaidtahiri.github.io/ai-mastery/lessons/79-clearance-retrieval/) | Clearance-aware retrieval | Lessons 54 and 78 | OWASP LLM Top 10 (sensitive information disclosure) | edge sec | live |
| 80 | [Auditing and tamper-evident logs](https://jamshaidtahiri.github.io/ai-mastery/lessons/80-auditing/) | Auditing | Lesson 78 | RFC 6962 section 2.1; NIST AI 600-1 | edge sec | live |
| 81 | [Red-teaming your own system](https://jamshaidtahiri.github.io/ai-mastery/lessons/81-red-teaming/) | Red-teaming | Lesson 73 | MITRE ATLAS; OWASP LLM Top 10 | edge sec | live |

## Stage 13 · Build agentRAG end to end

| # | Lesson | Topics | Needs first | Read beside it | Extras | Status |
|---|---|---|---|---|---|---|
| 82 | [Grounded answers with citations](https://jamshaidtahiri.github.io/ai-mastery/lessons/82-synthesis-citations/) | Synthesis & citations | Lessons 55 and 60 | Huyen, AI Engineering ch 6; ALCE paper | edge sec | live |
| 83 | [Validation and refusing without evidence](https://jamshaidtahiri.github.io/ai-mastery/lessons/83-validation/) | Validation | Lessons 65 and 82 | Huyen, AI Engineering ch 4 | edge sec | live |
| 84 | [Evaluating the whole system](https://jamshaidtahiri.github.io/ai-mastery/lessons/84-rag-evaluation/) | Evaluation | Lessons 56, 66 and 83 | Huyen, AI Engineering ch 3, 4 and 8; MT-Bench paper | edge sec | live |
| 85 | [Backend, API, UI and authentication](https://jamshaidtahiri.github.io/ai-mastery/lessons/85-backend-ui-auth/) | Backend, API, UI, auth | Lesson 78 | Huyen, Designing ML Systems ch 7 and 10; OWASP Password Storage Cheat Sheet | edge sec | live |
| 86 | [Observability without a cloud](https://jamshaidtahiri.github.io/ai-mastery/lessons/86-observability/) | Observability | Lessons 80 and 85 | Huyen, AI Engineering ch 10; OpenTelemetry GenAI conventions v0.1.0 | edge sec | live |
| 87 | [agentRAG: the whole system](https://jamshaidtahiri.github.io/ai-mastery/lessons/87-agentrag/) | agentRAG | all of stage 13 | LLM Engineer's Handbook ch 10 and 11; Huyen, AI Engineering ch 10 | edge sec | live |

## Optional stage projects

One small build at the end of each stage, an hour or two, unmarked, that reuses the stage and feeds agentRAG. Stages 1 to 6 are live; each later stage gets its project when the stage is written. Stage 13 is itself the project.

| Stage | Project | What you build | Status |
|---|---|---|---|
| 1 | A tiny search by hand | rank ten short notes against a question by the cosine of their word counts, in NumPy, and see which words decide the order | live |
| 2 | Sort your own messages | label 100 short messages of your own, train a logistic-regression classifier, and report precision and recall on ones it never saw | live |
| 3 | Plan a delivery round | an A* route over a small map, then a planner that orders three pickups for one drone | live |
| 4 | A digit reader on a tight budget | train a small network, store it in int8, and measure its size, speed and accuracy against the float version | live |
| 5 | An offline voice command box | recognise five spoken commands and answer each one out loud, with no internet | live |
| 6 | An offline chat program with a fixed answer form | a small open-weight model that runs on your machine and always answers in a fixed form your code can check | live |
| 7 | Teach a model with a reward you can check | a grid-world drone that learns to land with Q-learning, then a tiny reward-checked run on arithmetic | live |
| 8 | Hold a simulated drone at a height | a PID loop fed by a Kalman filter, tested in simulation with noisy sensors | live |
| 9 | Search over your own ten documents | chunk, embed and index ten of your own files, then measure recall at 5 on questions you write | live |
| 10 | An agent with three tools that stops when it should | a loop with a budget, three tools and a stop rule, run several times on the same tasks | live |
| 11 | Two agents that hand over work and survive a restart | a supervisor and a worker on your own runtime, stopped halfway and started again with nothing done twice | live |
| 12 | Pack the agent for an air-gapped machine | a signed model file, pinned packages, an offline install checklist and an audit log | live |

## Changes for planned lessons, from the course review

From the Dec 24 review (review/modernise-plan.md, sections B5 and C). Figures and versions in the review are checked again at their source when each lesson is built.

- **Lesson 42, RLHF and DPO: aligning an LLM:** C3, split by E1: short RLHF, then DPO by hand; GRPO and distillation move to Lesson 43.
- **Lesson 43, Reasoning models: GRPO and distillation:** C3 (E1): GRPO with a reward a program can check, and a section on on-policy distillation; notebook: tiny GRPO run on arithmetic with Qwen3-0.6B and a rank-1 LoRA in Colab, saved results for no GPU.
- **Lesson 50, Learned control and sim-to-real:** C13: short section on vision-language-action models for robots (SmolVLA named as the small one that runs on a processor; check the licence and size at source).
- **Lesson 51, Ingestion and chunking:** C4: one-screen threat primer here, pointing to Lesson 73, since security corners start now.
- **Lesson 54, Hybrid retrieval: BM25, dense and fusion:** C6: third retrieval route beside BM25 and embeddings: an agent searching with simple keyword tools; compare all three on the learner's own questions.
- **Lesson 55, Query rewriting and reranking:** C6 and C7: keep ColBERTv2 and PLAID; add late interaction over page images (no OCR) with the storage sum per page, for manuals full of drawings and tables.
- **Lesson 59, Knowledge graphs and GraphRAG:** C8: compare graph and plain retrieval on simple and multi-step questions, add up the cost of building the graph, finish with routing each question to one or the other.
- **Lesson 60, The agent loop:** C2 and B5 (E1): the loop itself, with a step budget and stop conditions in brief (the full harness is Lesson 62); first agent flight recorder: recorded runs replayed step by step, with one branch point.
- **Lesson 61, Tool use: schemas, validation, sandboxing:** C4, C10, B5: sandbox ladder (process, container, small VM; the smolagents local Python runner is not a sandbox); approvals show the raw command, never the agent's summary; flight recorder with an approval removed.
- **Lesson 62, The agent harness: budgets, compaction and skills:** C2 (E1): the harness: step and token budgets, stop conditions, trimming tool results, compaction, a notes file that survives a restart, instructions loaded only when needed, Agent Skills; flight recorder replay.
- **Lesson 63, Agent memory:** C2: compaction and notes across sessions, building on Lesson 62.
- **Lesson 64, Planning: ReAct and plan-and-execute:** B5: flight recorder replay.
- **Lesson 65, Reflection, Self-RAG and CRAG:** C6: Self-RAG and CRAG taught as the papers that led to agentic search.
- **Lesson 66, Agent evaluation and traces:** C9 and B5: run every task several times and report the spread; include tasks where the right action is no tool call; check the parser before blaming the model; flight recorder replay.
- **Lesson 68, Multi-agent patterns: supervisors and teams:** C1 and B5: when not to use multi-agent: same 20 tasks, one agent against a small team at the same token budget; rule: split work that divides into independent parts, keep step-by-step work with one agent; flight recorder replay.
- **Lesson 70, Agent protocols: MCP, A2A and your own messages:** C5: teach the current MCP and A2A versions, pinned, with one line on what older tutorials show; check Infante chapter 13 against the current MCP first.
- **Lesson 72, Your own agent runtime:** C11: the lesson's test is stopping halfway and starting again: saved state after each step, no action done twice, approvals that wait; compare with LangGraph and Pydantic AI at the end.
- **Lesson 73, The LLM threat model:** C4: the 2026 OWASP LLM list and the OWASP Top 10 for Agentic Applications, each of the ten mapped to the lesson whose security corner tries it; fixed controls first, filters only as an extra layer.
- **Lesson 74, Quantisation in depth: GGUF, GPTQ, AWQ:** C13: shrink the KV cache beside the weights, measured at 8-bit and 4-bit in llama.cpp; check at build time whether TurboQuant is in llama.cpp (the review says it is not).
- **Lesson 77, Supply-chain integrity:** C12: sign a model file and verify it offline, keep an AI bill of materials; signing proves integrity and origin, not safety; converted and merged weights count as new items.
- **Lesson 78, Hardening and access control:** C10 and C13: sandbox ladder revisited; NIST control overlays for agents mentioned as coming, checked again when built.
- **Lesson 81, Red-teaming your own system:** C4: security corner uses the 2026 lists.
- **Lesson 84, Evaluating the whole system:** C13: judge bias, and the judge compared with 20 answers marked by hand.
- **Lesson 86, Observability without a cloud:** C13: OpenTelemetry names for agent steps, pinned to the version current at build time.
- **Stage 10:** C13: the SLP3 agents chapter was still unwritten in the Aug 2026 draft; check again when building Stage 10 readings.
- **Stage 12:** C4: replace the older OWASP list on the sources page with the 2026 edition and add the agentic list.

## Drive copies waiting for a new upload

Notebooks already in Drive that were corrected later in the repo. The list is put to you once, as a batch, before new copies go up and the old ones go to Drive's bin.

None. On Dec 25, at your word, Lessons 1 to 30 were replaced in Drive (30 old copies to the bin) and Lessons 31 to 44, both paper notebooks and the Stage 1 to 7 projects were added.
