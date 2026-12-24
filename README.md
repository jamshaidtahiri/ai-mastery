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
assets/site.css               the design system: tokens, type, top bar, buttons, section bar, footer
assets/site.js                menu, reading progress, section tracking, "continue where you left off"
assets/fonts/                 Inter and Literata, self-hosted (SIL Open Font License), so pages work offline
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

1. Add the page as `lessons/NN-slug/index.html`, including a real-world meaning section with everyday examples (and an interactive example where it fits). Start from Lesson 1's page and keep its shared parts, which come from the design system (see below): the top bar, the lesson header (breadcrumbs, pills, action buttons, key-term chips), the section bar, the "What next" pager and the footer. The top bar's **Lessons** link points to the home page's stage list, so you no longer edit the bar on every page.
2. Add the notebook as `notebooks/lesson-NN-slug.ipynb`, with a runnable real-world examples section. Keep widget cells free of saved widget state so GitHub renders the file, and put the Colab badge in the first cell.
3. On the lesson page, link the notebook three ways: the GitHub file, the Colab badge, and `../../lab/notebooks/index.html?path=lesson-NN-slug.ipynb`.
4. In `concept-map/index.html`, mark the lesson's topics done in the `N` array (`"done"` plus the relative lesson link) and move `"next"` along.
5. On `index.html`, add the lesson and its cheat sheet under its stage card (an `<li>` in its `.lessons` list), move the `active` class and the "In progress" pill to the current stage, and update the topic counts and the figures row under the hero. Add the new terms to `glossary/index.html`.
6. Push to `main`. The workflow redeploys the site and rebuilds the lab.
7. Keep the permanent copies in step: put the notebook in the lesson's Google Drive folder (AI Learning > Lesson NN) so it opens in Colab, and add a lesson sub-page under the course's hub page in Notion (From the dot product to Agentic AI) linking the lesson page, cheat sheet, notebook (repo, Colab, Drive) and readings.

## Teaching and layout rules (every lesson follows these)

Written for a learner with school maths who is not yet confident in it.

**Teaching**
- One idea per section, in plain words, with an everyday example before any symbol.
- Nothing is used before it is explained. If a later section needs a word, it says which section explains it ("section 11 shows how").
- A worked example with small numbers comes first; the formula comes after, as a summary of what the example did.
- Every section ends with something to do: a slider, a step-through or a quick check.
- Every quiz option that is wrong says what thinking leads to it and how to fix it (the fifth item of each question in the quiz data; `HINTS` in the notebook). Never just "wrong".
- The quiz only asks about things the lesson teaches.
- Extra depth (more dimensions, where it comes back later, install steps) goes in a folded `details.gf` block marked "Go further · optional". Its section keeps its id, and `site.js` opens the fold when a link points into it.

**Layout**
- One clear next step per screen. The lesson top has the title, one sentence on what you will be able to do, one line (stage, time, maths needed), one primary button and one line of quiet links. Nothing else above the route card.
- The route card (`.am-route`) lists the four phases only, each a single link with a `data-secs` list; the section bar (`.am-toc`) lists the sections. Never list the sections twice.
- Number the main sections 1, 2, 3 … in reading order; the section bar uses the same numbers.
- Progress words must be true: "visited" for sections scrolled to, quiz scores for what was answered, and "has a lesson" or "lesson ready" for what the course has published. Never "done" or "read" for something the learner may only have scrolled past.
- No builder notes on learner pages (link formats, file names to edit); those live here.
- On a phone nothing important hides in a sideways scroll: shelves wrap, the concept map becomes a list, tables are short.
- Check every page at phone and desktop width, light and dark, before pushing.

## Design system

Every page links `assets/site.css` first, then keeps only its own layout rules in a short `<style>` block that uses the shared tokens. Change a token once and every page follows, in light and dark.

- **Tokens:** `--bg`, `--bg2`, `--bg3` (ground and surfaces), `--ink`, `--mute`, `--line`, `--line2`; `--acc` prussian blue for things you can act on and for vector **b**; `--hot` carmine for your path, progress and highlights (the shadow, the thread on the concept map); `--ok` and `--bad` for quiz feedback. Each one has a light and a dark value through `light-dark()`, and `data-theme="light"` or `"dark"` on `<html>` forces one.
- **Type:** Literata for headings, Inter for text, the system monospace for maths and code. Body 16.5px.
- **Components:** `.am-top` top bar (turns into a Menu button under 1020px), `.am-crumbs` breadcrumbs, `.am-btn` (`.pri`, `.hot`), `.am-pill` (`.hot`, `.acc`, `.ok`), `.am-continue` resume card, `.am-toc` sticky section bar, `.am-pager` next steps, `.am-foot` footer.
- **Learner path:** a lesson page sets `<body data-lesson="NN-slug" data-title="Lesson N · Title">`, lists its sections in `<nav class="am-toc">` (one `<li><a href="#section-id">` per section) and adds `<i class="am-read">` to the top bar. `site.js` then highlights the current section, marks the ones already read with a red dot, draws the reading progress line, offers "Pick up where you stopped" and feeds the "Continue where you left off" card on the home page. Progress stays in the browser's local storage; nothing is sent anywhere.
- **Each page has one picture that does its job:** the home page draws the dot product turning into a route through the course; a lesson opens with `.am-route`, its sections grouped into four phases (build it by hand, add the angle, use it, prove it), and `site.js` counts the sections visited in each phase and in `#am-route-count`; the concept map opens with a ring of the 13 stages sized by their topics and filled as lessons are added (on a phone the map is a list of topics by stage); the sources page shows the core books and papers as a shelf of spines that link to their entries; the glossary opens with flip cards for practice (built from the entries themselves, so new terms join automatically); the cheat sheet opens with the key formula, each part labelled (hidden when printing, so the sheet still fits one page); the 404 page draws an arrow that points off the map and a dashed one home. A new lesson copies Lesson 1's `.am-route` block and sets each phase's `data-secs` to its own section ids.
- **Accessibility:** a skip link on every page, visible focus rings, 44px touch targets, reduced motion respected, text contrast checked in both themes.

## GitHub Pages setup (once)

Settings > Pages > Build and deployment > Source: **GitHub Actions**.
