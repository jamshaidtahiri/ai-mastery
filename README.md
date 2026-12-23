# From the dot product to Agentic AI

The repository and site address keep the short name `ai-mastery`, so existing links keep working.

A thirteen-stage AI course, from math fundamentals to an offline agentic RAG system (agentRAG). Open-weight models and open-source tools only.

**Site:** https://jamshaidtahiri.github.io/ai-mastery/

See [sources/](https://jamshaidtahiri.github.io/ai-mastery/sources/) for the reading list per stage.

| Stage | Topic |
|---|---|
| 1 | Math foundations |
| 2 | Classical machine learning and probabilistic models |
| 3 | Search and classical planning |
| 4 | Neural networks and PyTorch |
| 5 | Vision, sequences and speech |
| 6 | Transformers, LLMs and LLM engineering |
| 7 | Reinforcement learning |
| 8 | Robotics and control |
| 9 | Knowledge representation, ingestion and retrieval |
| 10 | Single agents: loops, tools and memory |
| 11 | Multi-agent systems and framework design |
| 12 | Edge and secure deployment |
| 13 | Build agentRAG end to end |

## What's here

```
index.html                    home page: the 13 stages, lessons and topics
concept-map/index.html        interactive map of all 85 topics and their dependencies
lessons/01-vectors/index.html lesson page (interactive, plain HTML/CSS/JS)
lessons/01-vectors/cheatsheet/ one-page printable summary of the lesson
glossary/index.html           every term in the course, linkable by #term-id
sources/index.html            the 12 core books and papers plus free open extras, mapped chapter by chapter to each stage
notebooks/                    one Jupyter notebook per lesson, with ipywidgets slider labs
assets/site.css               the shared top bar used by every page
jupyterlite/requirements.txt  packages for the in-browser notebook lab
.github/workflows/pages.yml   builds the lab and deploys the site to GitHub Pages
```

There is no build step for the pages themselves: every page is a static file you can open directly. The workflow only adds the JupyterLite lab under `/lab` when it deploys.

## Ways to run a notebook

- **Colab:** the "Open in Colab" badge on each lesson page, or `https://colab.research.google.com/github/jamshaidtahiri/ai-mastery/blob/main/notebooks/<notebook>.ipynb`.
- **In the browser, nothing installed:** the site's Notebook lab (JupyterLite, Python compiled to WebAssembly). The first start downloads the runtime.
- **Locally:** `pip install jupyterlab numpy matplotlib ipywidgets plotly`, then `jupyter lab notebooks/`.
- **Air-gapped:** on a connected machine `pip download jupyterlab numpy matplotlib ipywidgets plotly -d wheels`; carry `wheels/` and this repo across; then `pip install --no-index --find-links wheels jupyterlab numpy matplotlib ipywidgets plotly`. The lesson pages and concept map also open straight from disk.

## Adding a lesson

Every lesson carries these standing parts:

- **Physical meaning and everyday examples** for each concept, on the lesson page and in the notebook, not only the maths (Lesson 1: "Real-world meaning" section, notebook section 4b).
- **Glossary update:** every new term gets an entry in `glossary/index.html` (definition, what it means in the real world, the lesson section where it first appears, related terms), and the lesson page links its key terms to `../../glossary/#term-id`.
- **Cheat sheet:** a one-page, printable summary at `lessons/NN-slug/cheatsheet/index.html` (formulas, physical meaning, values to remember, code, common mistakes, where it comes back), linked from the lesson's menu and the home page.
- **Step-through animations** for the harder ideas (backpropagation, attention and similar): a play-pause view with Back and Next that moves one step at a time and works with the keyboard (Lesson 1: "Watch it compute").
- **Edge corner, from stage 4 on:** run the lesson's model on a CPU or a small board, measure speed and memory, and show what quantisation changes.
- **Security corner, from stage 9 on:** how the lesson's part of the system can be attacked (prompt injection, poisoned documents, data leakage, tool abuse) and the defence, tried on your own offline setup.
- **Paper walk-through, from stage 6 on:** each key paper gets a walk-through page and a re-implementation notebook (stage 6: Attention Is All You Need, DDPM; stage 9: ColBERTv2, PLAID, GraphRAG; stage 10: Self-RAG, CRAG). See `sources/`.
- **Readings:** the lesson names the chapter or paper section to read beside it, from the stage's list on `sources/`. Where a book uses a paid API or cloud service, the lesson uses an open-weight model or open-source tool instead.

1. Add the page as `lessons/NN-slug/index.html`, including a real-world meaning section with everyday examples (and an interactive example where it fits). Link `../../assets/site.css` in the head and copy the `<nav class="am-top">` top bar from an existing lesson, adding the new lesson to the bar on every page.
2. Add the notebook as `notebooks/lesson-NN-slug.ipynb`, with a runnable real-world examples section. Keep widget cells free of saved widget state so GitHub renders the file, and put the Colab badge in the first cell.
3. On the lesson page, link the notebook three ways: the GitHub file, the Colab badge, and `../../lab/notebooks/index.html?path=lesson-NN-slug.ipynb`.
4. In `concept-map/index.html`, mark the lesson's topics done in the `N` array (`"done"` plus the relative lesson link) and move `"next"` along.
5. On `index.html`, add the lesson and its cheat sheet under its stage card and update the topic counts. Add the new terms to `glossary/index.html`.
6. Push to `main`. The workflow redeploys the site and rebuilds the lab.
7. Keep the permanent copies in step: put the notebook in the lesson's Google Drive folder (AI Learning > Lesson NN) so it opens in Colab, and add a lesson sub-page under the course's hub page in Notion (From the dot product to Agentic AI) linking the lesson page, cheat sheet, notebook (repo, Colab, Drive) and readings.

## GitHub Pages setup (once)

Settings > Pages > Build and deployment > Source: **GitHub Actions**.
