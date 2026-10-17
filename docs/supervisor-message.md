# Supervisor kickoff message (Arnout Devos) — annotated

Received mid-October 2026 (before Check-in #1 on Oct 20). Original text in blockquotes,
explanation below each.

> To get familiar with the project, start with this exam-scoring toolkit:
> https://gitlab.ethz.ch/adevos/command_line_scoring/-/tree/openai-compatible-endpoints
> (run the demo and read `docs/ADAPT_AN_EXAM.md`). We may move to a joint repo across
> departments later.

- `command_line_scoring` is Devos' own starter code: a command-line pipeline that
  (a) feeds exam questions to an LLM, (b) collects the answers, and (c) scores them
  against the rubric. The specific **branch** `openai-compatible-endpoints` is the one
  to use: it lets the toolkit talk to any server that speaks the OpenAI chat-completions
  API, which is exactly what the Swiss AI platform does. The default branch probably
  targets a single vendor.
- "Run the demo" = install it, run its included sample exam end-to-end so you see the
  item format, the prompt, and the scoring output.
- `docs/ADAPT_AN_EXAM.md` = the guide for turning a *new* exam (ours: a D-PHYS exam
  from VMP) into the toolkit's machine-readable item format. This is the main manual
  work of the first weeks.
- "Joint repo across departments later" = the 16 teams may eventually contribute to one
  shared harness repo. So: write code that is modular and department-agnostic where
  possible, and keep D-PHYS-specific material (exams, parsers) clearly separated.
- The GitLab is ETH-hosted: needs ETH login, and from outside it was unreachable
  (connection refused), so probably ETH network/VPN. Clone into `external/`
  (git-ignored) with `git clone -b openai-compatible-endpoints <url>`.

> Exams: the project isn't only about exams, but they're an easy dataset to collect,
> so we'll start there. The student association of the department you're working on
> probably keeps a collection of past exams and you can directly access it online
> (e.g. VIS → https://exams.vis.ethz.ch/, SMW → https://exams.smw.ethz.ch/).

- The long-term goal is "AI scientist for physics research"; exams are the first,
  cheapest proxy because they come with ground truth (official solutions and points).
  Later phases may add other tasks (e.g. research problems, lab-style tasks).
- Each department's student association runs an exam collection website (VIS =
  computer science association; SMW = another department's association). For D-PHYS
  it is **VMP** (Verein der Mathematik- und Physikstudierenden):
  https://exams.vmp.ethz.ch/ (landing page: https://vmp.ethz.ch/en/studies/exam-collection/).
  It hosts past written exams with community-written solutions per task, plus oral
  exam protocols. Access requires an ETH login. Note: the solutions there are partly
  *student-written* ("Community Solutions"), not always official — record provenance
  per item.

> API key: Open models (Gemma 4, Nemotron 3, …): https://serving.swissai.svc.cscs.ch/

- The Swiss AI Research Platform (run on CSCS, the Swiss supercomputing centre) serves
  open-weight models through an **OpenAI-compatible** API. Sign in on that page to get
  a personal key (format `sk-rc-...`).
- Base URL: `https://api.swissai.svc.cscs.ch/v1`; auth header
  `Authorization: Bearer <key>`; `GET /v1/models` lists what is currently served
  (Apertus, Gemma, Nemotron, GLM, Kimi, …; the list changes over time).
- Because these models are open-weight and hosted in Switzerland by the research
  platform, it is **the one endpoint where solutions and rubrics are allowed to go**.

> ⚠ IMPORTANT – Don't leak data or keys: leaked data could end up in model training and
> spoil the benchmark.

- The benchmark only measures something if the models have never seen the exam
  solutions. Anything sent to a commercial API, pasted into ChatGPT/Claude web, or
  pushed to a public GitHub repo can end up in a future model's training set
  ("contamination"), which would make future scores meaningless.

> Never send solutions or rubrics to closed-model APIs. Use those for exam questions only.

- Closed models = OpenAI (GPT), Anthropic (Claude), Google (Gemini) etc. via their
  commercial APIs. You *may* ask them exam **questions** (the questions are often public
  anyway, and that's how you benchmark them). You must **never** include the solution or
  the points rubric in a prompt to them — not for grading, not for "checking", not for
  reformatting. Grading with an LLM judge must therefore use open models on the Swiss AI
  endpoint (or local models).

> Keep exams, solutions and results out of public repos, chats and other cloud tools.
> Use private repos and keep data in git-ignored folders.

- Repo: private (ETH GitLab or private GitHub). Data: `data/` is git-ignored here so it
  can never be committed by accident. "Chats and cloud tools" = don't paste exam
  content into public Slack channels, Discord, publicly shared Google Docs, ChatGPT, etc.
  Results count as data too (they reveal the questions/answers).

> Keep API keys in a git-ignored `.env`. Never commit, paste or share them. If one
> leaks, revoke it right away if possible (e.g., Swiss AI key is basically irrevocable).

- `.env` at repo root, ignored by git, loaded with `python-dotenv`. `.env.example`
  documents the variable names without values. If a closed-model key leaks, revoke it
  in the vendor console immediately. The Swiss AI key cannot be revoked, so treat it as
  a one-shot secret: never print it, never log it, never share screenshots with it.
