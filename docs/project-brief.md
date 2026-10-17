# Project brief — extracted from `dsl_intro_f26_public.pdf` (DSL F2026 kickoff slides)

Source PDF: `../dsl_intro_f26_public.pdf` (one level above this repo). Pages 35–37 are
our project; pages 3–5 are the course rules.

## Course: Data Science Lab, Fall 2026 (ETH AI Center)
- Lead lecturer: PD Dr. Alexander Ilic (Exec. Director, ETH AI Center)
- Lecturer & course coordinator: Dr. Arnout Devos (AI4Research Tech Lead) — our supervisor
- Science coaches: Profs. Valentina Boeva, Fanny Yang, Julia Vogt, Mrinmaya Sachan
- Head TA: Paola Malsot (paola.malsot@ai.ethz.ch, Slack preferred)
- Course material via Slack / mail. Slack channel includes students, challenge givers, coaches.
- Extra compute: align with the team coach.

### Learning objectives
Hands-on ML "in the wild": derive goals/KPIs from stakeholder needs; data cleaning and
pre-processing; design/develop/evaluate models as a team; debug & tune; communicate
results orally and in a written report to technical and non-technical stakeholders.

### Project setup & grading
- Teams of two, one assigned case. ~840 h total => ~2–3 days/week/person.
- Academic coach: scientific, technical and team coaching.
- Challenge giver: provides data, plays customer/domain expert.
- **Pass/fail**, components: report submitted on time; regular interactions with coach
  (2–4×/month) and challenge giver (1×/month); positive challenge-giver feedback on
  stakeholder & change management; clear project setup with roles & responsibilities;
  quality of presentation & results. Report must outline each member's contribution.
  Bonus: helping other teams on Slack.
- Past posters/reports: https://ai.ethz.ch/education/courses/datasciencelab.html

### Dates (2026)
| Event | When | Where |
|---|---|---|
| Kick-off | Wed Sep 23, 13–15 | Zoom |
| Project preferences due | Sun Sep 27 | form |
| Groups assigned | Mon Sep 28 | Google Drive sheet (Slack) |
| **Check-in #1** (scoping & setup review) | **Tue Oct 20, 13–15** | Zoom |
| Check-in #2 (half-time progress) | Tue Nov 17, 13–15 | ETH AI Center, OAT X 11 |
| Final poster / networking | Tue Dec 15, 13–15 | OAT X 11 |
| **Written report due** | **Fri Dec 18** | — |

## Projects 9–24: "The AI Scientist — ETH benchmark & harness for frontier models"
Challenge giver & coach: Dr. Arnout Devos, ETH AI Center, arnout.devos@ai.ethz.ch

> Building the best agent for ETH research. One ETH department per team: how far do
> today's models get on real problems from that field — and how much further does a
> well-engineered harness take them?

16 teams, 16 departments, one project ID each. **ID 23 = D-PHYS (Physics)** — us.
Others: 9 D-ARCH, 10 D-BAUG, 11 D-BIOL, 12 D-BSSE, 13 D-CHAB, 14 D-EAPS, 15 D-GESS,
16 D-HEST, 17 D-INFK, 18 D-ITET, 19 D-MATH, 20 D-MATL, 21 D-MAVT, 22 D-MTEC, 24 D-USYS.
(Useful: the D-MATH team (19) works on the closest domain and shares the VMP exam collection.)

### Dataset — "Real exams and rubrics: a verifiable proxy for each domain"
1. Professors & student clubs give real exams and official rubrics (example: vis.ethz.ch, 100+ exams).
2. Questions become machine-readable, scored items.
3. Models answer through a shared harness.
4. Held-out exams guard against contamination.

Inside one item: the question as students saw it; solution by professors/students;
points per step; domain, difficulty, language.

**NOT A GRADING TOOL.** The rubric is only the measuring stick. What we study is the
model — and the harness we build around it. Exam material and rubrics only — no student
submissions.

### Evaluation — "How far models get — and what better engineering adds"
- **Primary metric: exam score** — % of rubric points → ETH grade 1–6.
- Score per domain, question type and difficulty.
- **Harness lift**: tools, retrieval, self-check, multi-agent.
- Agreement with human grading (Cohen's κ, mean point error).
- Robustness: repeated runs, pass@k.
- **Models under test — open weights first**: Apertus (Swiss National AI Institute),
  Gemma 4 (Google), Nemotron 3 (NVIDIA), Kimi K2.7 (MoonshotAI), GLM 5.2 (Zhipu AI).
- Compute: an API key for every student (Swiss AI platform).
- **Deliverable**: a working harness, your department's leaderboard, and evidence of
  what actually helped.

## Related sibling project (context only)
Project 0 (template slides, Dr. Gerd Kortemeyer): clustering of handwritten exam
solutions — a *grading* project. Ours is explicitly not grading; useful only as a
pointer to prior ETH work on exam digitisation.
