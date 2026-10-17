# D-PHYS exam structure and proposed model input / output format

Based on reading Physik I exams + official solutions (Ensslin HS25/FS26, Dissertori 2007)
and the capability tests of the Swiss AI endpoint (2026-10-17). To be validated on more
courses (Elektrodynamik, QM I) and discussed with Devos at Check-in #1.

## 1. How the exams are built
- **Cover sheet** with rules, allowed aids, and a **points table per Aufgabe** (e.g. 20/10/9/11/10 = 60).
- **Aufgaben** (problems), each worth N points, split into **Teilaufgaben** (a), (b), …
  with the points **printed next to each sub-question**: "(2 Punkte)", "(1 Punkt)".
- Two question types:
  1. **Multiple choice** blocks ("Konzeptfragen", recent Ensslin exams: 20 × 1 point, one
     correct option A–D, no negative marking).
  2. **Free-response derivations**: set up equations of motion, dimensional analysis,
     integrals, thermodynamic cycles … Often with a **figure** (sketches of the setup).
     Sub-questions frequently depend on earlier ones (follow-through).
- Language: German for the Bachelor physics exams; some courses English. Hints
  ("Hinweis: …") are part of the question.

## 2. What the official solutions contain
- Same document structure with a **worked solution** after each sub-question.
- **Step-level point marks inline**: 2026 "[0.5 Punkte]" after each step, 2007 red "(1)",
  "(1/2)" after each equation. ⇒ The official solutions **are** step rubrics, not just
  reference answers. The manifest for the toolkit can be built from them.
- MC solutions: the correct option is marked (bold).
- Not all exams have an official solution (120 of 191 in the first 7 courses).

## 3. PDF → machine-readable items: text extraction is not enough
- `pymupdf` text: prose fine, but umlauts come out as separated diacritics ("f¨ur") and
  **equations are scrambled** (fractions, sqrt, sub/superscripts lose structure). Unusable
  for derivation-heavy content.
- Rendered page images (100–110 dpi PNG) are perfectly legible and are read correctly by
  the multimodal models on Swiss AI (Gemma 4 31B, Qwen 3.8, Kimi K2.7, Apertus v1.5).
- ⇒ **Transcribe once, review, store as text.** Pipeline proposal:
  1. Render exam and solution pages to PNG.
  2. Transcribe to Markdown + LaTeX with a vision model (open model on Swiss AI, e.g.
     Gemma 4 31B; solutions must *only* go to open models). Alternative tools to evaluate:
     Marker / MinerU / Nougat (local, open source).
  3. Human spot-check (we are physics students: 5–10 min per exam).
  4. Segment into items (see §4). Figures stay as cropped PNGs attached to the item.

## 4. Item schema (one record per Teilaufgabe) — draft
```json
{
  "item_id": "PhysikI/HS25_ensslin/3b",
  "course": "Physik I", "department": "D-PHYS", "semester": "HS25", "professor": "Ensslin",
  "exam_file": "wq2npp8i.pdf", "solution_file": "wq2npp8i.solution.pdf",
  "language": "de", "type": "free_response",          // or "multiple_choice"
  "problem_id": "3", "problem_title": "Der Weltraumlift", "part_id": "3b",
  "context": "<problem statement shared by all parts, Markdown+LaTeX>",
  "figures": ["figs/wq2npp8i_p14_fig1.png"],
  "question": "(b) Berechnen Sie den Radius r_S des geostationären Orbits ...",
  "depends_on": ["3a"],                                   // earlier parts whose results may be used
  "max_points": 1,
  "mc_options": null, "mc_answer": null,                  // for multiple_choice items
  "reference_solution": "<worked solution, Markdown+LaTeX>",
  "rubric": [                                             // = toolkit manifest items
    {"rubric_item": "3.b.1", "rubric_name": "Kräftegleichgewicht G mM/r_S^2 = m ω^2 r_S", "max_points": 0.5, "score_mode": "step", "score_step": 0.5},
    {"rubric_item": "3.b.2", "rubric_name": "Auflösen: r_S = (GM/ω^2)^{1/3}",             "max_points": 0.5, "score_mode": "step", "score_step": 0.5}
  ],
  "tags": {"topic": "gravitation", "difficulty": null}
}
```
Notes: `rubric` maps 1:1 onto `command_line_scoring`'s `rubric_manifest.json` entries
(`rubric_item`, `rubric_name`, `max_points`, `part_id`, `problem_id`, `score_mode`,
`dependencies`), so the toolkit's validator and compiler can be reused. MC items use
`score_mode: allowed, allowed_points: [0, 1]`, `correct_option`.

## 5. What the model under test receives (answering step)
- **Text prompt** (works for every model, incl. text-only Nemotron/GLM): course, language,
  allowed aids, the problem `context`, previous parts' *questions* (not solutions) for
  dependent items, the `question`, "answer in Markdown with LaTeX, show derivation, state
  the final result clearly". Optionally the figure as `image_url` for multimodal models.
- Granularity options to benchmark: (a) one call per Teilaufgabe, (b) one call per
  Aufgabe (all parts at once, closer to the real exam, allows follow-through),
  (c) whole exam. Start with (b).
- **Never** include `reference_solution` or `rubric` in this prompt. Closed models are
  allowed here (questions only).

## 6. What the judge receives and returns (scoring step)
- Judge = open model on Swiss AI (sees rubric + solution + model answer). Candidates:
  Gemma 4 31B, GLM 5.3, Nemotron 3, Qwen 3.5 397B; evaluate judge agreement with us.
- Input: question, reference solution, rubric items, the model's answer (text; the
  rendered-PDF route of the toolkit is unavailable on Swiss AI).
- Output: the toolkit's JSON contract, so `compile_ai_grades.py` and the review workbook
  work unchanged:
  `{"grades":[{"rubric_item","rubric_name","max_points","awarded_points","explanation"}],
    "human_review_recommended": bool, "human_review_reason": str}` — enforced with
  `response_format: json_schema` (verified working on the endpoint).
- Exam score = Σ awarded / Σ max → % → ETH grade (define mapping with Devos).
- Validation: we hand-grade a sample of model answers and measure κ / mean point error
  of the judge (brief's "agreement with human grading").

## 7. Open points for Devos
- Transcription tool: LLM-vision vs Marker/MinerU; acceptable error rate?
- Granularity of the answering call (per part vs per Aufgabe).
- Judge model choice and whether a text-only judge suffices (figures only in questions).
- Grade mapping % → 1–6 (course-specific curves vs linear 4.0 at 50–60 %).
- Contamination: VMP exams are public to ETH students; which to hold out?
