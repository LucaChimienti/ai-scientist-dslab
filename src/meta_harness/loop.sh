#!/usr/bin/env bash
# Unattended meta-harness search: Claude Code proposes candidates, this script evaluates them.
# Goal (user, 2026-11-28): ONE common harness that improves every target model.
#
#   src/meta_harness/loop.sh [ITERATIONS]          (from the repository root; default 3 iterations)
#
# Start it detached, so it survives the Claude Code / VS Code / SSH session that launched it:
#   setsid nohup src/meta_harness/loop.sh 3 > data/meta_harness/loop.log 2>&1 < /dev/null &
# (A run started as a session's background task died with that session on 2026-11-27.)
#
# Each iteration K:
#   1. propose   the proposer (default: Kimi K3.1 Pro through src/meta_harness/proposer.py, an open model on
#                the SwissAI endpoint; PROPOSER=claude uses `claude -p` with your Claude Code login) reads the
#                frontier and traces, writes 3-6 new candidates, lints them, and lists their IDs in
#                data/meta_harness/iterations/K/candidates.txt. It cannot run the runner or the held-out test.
#   2. screen    runner.py --screen 4 on all new candidates x all target models, one process per model.
#   3. full      candidates that pass the common-harness rule (frontier.py promote: mean screen gain over the
#                parent > MARGIN across the models, no model worse than -MARGIN) get all 12 exams on every
#                model (one runner process per model, in parallel).
#   Each finished iteration writes iterations/K/DONE. On start, an iteration with candidates.txt but no DONE
#   (cut off by a reboot or a kill) is evaluated first and counts toward ITERATIONS; finished problems and
#   grades are reused. So after the Sunday-midnight reboot, relaunch with the iterations still wanted.
# Before anything, c000_baseline is evaluated on the full search set for every target (reused when done).
#
# Stop: `touch data/meta_harness/STOP` (checked between phases; the running phase finishes first).
# Environment:
#   MODELS="id id ..."   target models (default: Apertus 70B-thinking, thinking on, time limits fall back to the
#                        non-thinking version, see api.THINKING_FALLBACK; and Mistral Small 3.2, no thinking control)
#   BOOTSTRAP_SCREEN     earlier candidates screened on every target at start (default: none)
#   MARGIN=2.0           mean screen points over the parent needed for promotion (and the worst allowed loss)
#   CLAUDE_MODEL=...     model for the proposer (default: your Claude Code default)
#   MAX_TURNS=80         turn limit for one proposer run
#   PROPOSER=kimi        kimi (default: open model, proposer.py) or claude (Claude Code CLI)
#   META_HARNESS_MODE=text  the text search (mode.py): candidates_text/, data/meta_harness_text/, targets Apertus 1.5
#                        70B (no thinking) and Mistral; Kimi proposer only (traces hold judge feedback on the rubric)
#   PY=path              Python interpreter (default .venv/bin/python)
#   CLAUDE_BIN=path      PROPOSER=claude only: Claude Code binary (default: `claude` on PATH, else the newest VS
#                        Code extension binary)
# ANTHROPIC_API_KEY must be unset: with it, Claude Code bills that API key instead of your subscription
# (set ALLOW_API_KEY=1 to accept that).
set -euo pipefail

cd "$(dirname "$0")/../.."
ITERATIONS="${1:-3}"
export META_HARNESS_MODE="${META_HARNESS_MODE:-pages}"
if [[ "$META_HARNESS_MODE" == text ]]; then
  BASE=data/meta_harness_text; CANDIDATE_DIR=src/meta_harness/candidates_text
  DEFAULT_MODELS="CSCS-Inference/swiss-ai/Apertus-v1.5-70B RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506"
else
  BASE=data/meta_harness; CANDIDATE_DIR=src/meta_harness/candidates
  DEFAULT_MODELS="CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506"
fi
MODELS="${MODELS:-$DEFAULT_MODELS}"
# Earlier candidates screened on every target at start (reused when done), so the proposer sees how they do
# on a target added later (Mistral, 2026-11-28).
BOOTSTRAP_SCREEN="${BOOTSTRAP_SCREEN:-}"
MARGIN="${MARGIN:-2.0}"
MAX_TURNS="${MAX_TURNS:-80}"
PY="${PY:-.venv/bin/python}"
export PYTHONPATH=src

PROPOSER="${PROPOSER:-kimi}"
if [[ "$PROPOSER" == claude ]]; then
  if [[ -z "${CLAUDE_BIN:-}" ]]; then
    CLAUDE_BIN="$(command -v claude || true)"
    [[ -n "$CLAUDE_BIN" ]] || CLAUDE_BIN="$(ls -1d "$HOME"/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude 2>/dev/null | sort -V | tail -1 || true)"
  fi
  [[ -n "$CLAUDE_BIN" && -x "$CLAUDE_BIN" ]] || { echo "No Claude Code binary found; set CLAUDE_BIN or install claude and log in once." >&2; exit 1; }
  PROPOSER_DESC="claude ($CLAUDE_BIN)"
elif [[ "$PROPOSER" == kimi ]]; then
  PROPOSER_DESC="kimi (src/meta_harness/proposer.py, RCP-AIaaS/moonshotai/Kimi-K3.1-Pro)"
else
  echo "PROPOSER must be kimi or claude" >&2; exit 1
fi
if [[ "$PROPOSER" == claude && "$META_HARNESS_MODE" == text ]]; then
  echo "The text search uses the open-model proposer only (PROPOSER=kimi)." >&2; exit 1
fi
if [[ "$PROPOSER" == claude && -n "${ANTHROPIC_API_KEY:-}" && "${ALLOW_API_KEY:-0}" != 1 ]]; then
  echo "ANTHROPIC_API_KEY is set: Claude Code would bill it instead of your subscription. Unset it (or ALLOW_API_KEY=1)." >&2
  exit 1
fi
mkdir -p "$BASE/iterations"
rm -f "$BASE/STOP"
echo "== loop start $(date -u +%FT%TZ): $ITERATIONS iterations; proposer $PROPOSER_DESC"

# Machine-readable state for agents and src/meta_harness/loopctl.sh (status / stop / kill), rewritten at
# every phase change: host, loop PID and process group (kill the group to stop everything), current
# phase, iteration, and the PIDs of the runner or proposer processes working right now.
STATE="$BASE/loop_state.json"
LOOP_STARTED="$(date -u +%FT%TZ)"
LOOP_PGID="$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ' || true)"; [[ "$LOOP_PGID" =~ ^[0-9]+$ ]] || LOOP_PGID=0  # 0: no ps -o (Windows Git Bash)
LOOP_LOG="$(readlink -f /proc/$$/fd/1 2>/dev/null || echo unknown)"
PHASE=starting; ITER=""
state() {  # state PHASE [CHILD_PIDS comma-separated]
  PHASE="$1"
  printf '{"host": "%s", "pid": %d, "pgid": %d, "started_utc": "%s", "updated_utc": "%s", "iterations_requested": %d, "phase": "%s", "iteration": "%s", "child_pids": [%s], "log": "%s", "stop_file": "%s", "how_to_stop": "soft: touch the stop_file (ends after the current phase); now: kill -TERM -- -<pgid> on <host>, or src/meta_harness/loopctl.sh kill"}\n' \
    "$(hostname)" "$$" "$LOOP_PGID" "$LOOP_STARTED" "$(date -u +%FT%TZ)" "$ITERATIONS" "$1" "$ITER" "${2:-}" \
    "$LOOP_LOG" "$(readlink -f "$BASE")/STOP" > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"
}
trap 'state ended' EXIT
trap 'echo "== loop killed $(date -u +%FT%TZ)"; exit 143' TERM INT
state starting

stopped() { [[ -e "$BASE/STOP" ]] && { echo "STOP file found; ending after this phase."; return 0; } || return 1; }

# One runner process per model for the given candidates, all in parallel; waits for all of them.
evaluate() {  # evaluate LOGFILE_PREFIX EXTRA_ARGS -- CANDIDATE... ; models from $MODELS
  local prefix="$1" extra="$2"; shift 3
  local pids=() model
  for model in $MODELS; do
    $PY -u src/meta_harness/runner.py --candidate "$@" --model "$model" $extra \
      > "${prefix}${model//\//__}.log" 2>&1 &
    pids+=($!)
  done
  local failed=0 pid
  state "$PHASE" "$(IFS=,; echo "${pids[*]}")"
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  state "$PHASE"
  return $failed
}

# Phases 2-3 of iteration $1 from its candidates.txt; writes DONE. Returns 1 when no candidate passes lint.
evaluate_iteration() {
  local k="$1" dir="$BASE/iterations/$1" c cands=() promoted=()
  ITER="$k"
  while read -r c; do
    c="${c%$'\r'}"  # Windows: candidates.txt written with CRLF (2026-12-05)
    [[ -z "$c" ]] && continue
    if $PY src/meta_harness/lint.py "$c" >/dev/null; then cands+=("$c"); else echo "  $c fails lint; dropped"; fi
  done < "$dir/candidates.txt"
  ((${#cands[@]})) || { echo "  no candidate passed lint"; return 1; }
  stopped && return 2
  echo "== iteration $k: screen ${cands[*]} ($(date -u +%FT%TZ))"
  state screen
  evaluate "$dir/runner_screen_" "--screen 4" -- "${cands[@]}" || echo "  (some screen runs reported errors; see $dir)"
  stopped && return 2
  echo "== iteration $k: promote (margin $MARGIN)"
  state promote
  $PY src/meta_harness/frontier.py promote --candidates "${cands[@]}" --models $MODELS --margin "$MARGIN" \
    | tee "$dir/promoted.txt"
  mapfile -t promoted < <(awk '{print $1}' "$dir/promoted.txt" | sort -u)
  if ((${#promoted[@]})); then
    echo "== iteration $k: full ${promoted[*]} ($(date -u +%FT%TZ))"
    state full
    evaluate "$dir/runner_full_" "" -- "${promoted[@]}" || echo "  (some full runs reported errors; see $dir)"
  fi
  $PY src/meta_harness/frontier.py > "$dir/frontier.md"
  date -u +%FT%TZ > "$dir/DONE"
  state iteration_done
  echo "== iteration $k done ($(date -u +%FT%TZ)); leaderboard: $BASE/frontier.md"
}

# Bootstrap: the seed's full validation score on every target (reused when it exists).
mkdir -p "$BASE/iterations/0"
ITER=0; state bootstrap
echo "== bootstrap: c000_baseline on the full search set"
evaluate "$BASE/iterations/0/runner_" "" -- c000_baseline || echo "  (some c000 runs reported errors; see $BASE/iterations/0)"
if [[ -n "$BOOTSTRAP_SCREEN" ]]; then
  echo "== bootstrap: screen $BOOTSTRAP_SCREEN on every target"
  evaluate "$BASE/iterations/0/runner_screen_" "--screen 4" -- $BOOTSTRAP_SCREEN || echo "  (some bootstrap screens reported errors)"
fi
$PY src/meta_harness/frontier.py > /dev/null

remaining=$ITERATIONS
# Resume: iterations with candidates that were cut off before DONE (oldest first).
for k in $(ls -1 "$BASE/iterations" | grep -E '^[0-9]+$' | sort -n); do
  dir="$BASE/iterations/$k"
  [[ "$k" == 0 || -e "$dir/DONE" || ! -s "$dir/candidates.txt" ]] && continue
  ((remaining > 0)) || break
  stopped && exit 0
  echo "== resuming iteration $k"
  evaluate_iteration "$k" || true
  remaining=$((remaining - 1))
done

# Next iteration number: after every logged iteration and every iteration folder with candidates.
last=0
for k in $(ls -1 "$BASE/iterations" | grep -E '^[0-9]+$'); do
  [[ -s "$BASE/iterations/$k/candidates.txt" ]] && ((k > last)) && last=$k
done
if [[ -s "$BASE/history.jsonl" ]]; then
  logged=$($PY -c 'import json,sys; print(max(json.loads(l)["iteration"] for l in open(sys.argv[1]) if l.strip()))' "$BASE/history.jsonl")
  ((logged > last)) && last=$logged
fi

for ((k = last + 1; remaining > 0; k++, remaining--)); do
  stopped && break
  dir="$BASE/iterations/$k"
  mkdir -p "$dir"
  echo "== iteration $k: propose ($(date -u +%FT%TZ))"
  prompt="You are the proposer of the meta-harness search, iteration $k. Follow src/meta_harness/PROPOSER.md (loop mode).
Goal: ONE common harness that improves every target model; the same code and settings run on all of them.
Target models: $MODELS.
Read data/meta_harness/frontier.md (start with the 'Common harness' table), data/meta_harness/history.jsonl and the traces and grades under data/meta_harness/runs/.
Write 3 to 6 new candidates under $CANDIDATE_DIR/, lint each with
'.venv/bin/python src/meta_harness/lint.py <id>' until it passes, then write their IDs, one per line, to
$dir/candidates.txt and record the iteration with
'.venv/bin/python src/meta_harness/frontier.py log --iteration $k --candidates <ids> --note \"<diagnosis and what each candidate tests>\"'.
Do not run runner.py or test_heldout.py: this loop evaluates the candidates after you finish."
  ITER="$k"
  if [[ "$PROPOSER" == kimi ]]; then
    $PY -u src/meta_harness/proposer.py --iteration "$k" --models $MODELS --max-turns "$MAX_TURNS" \
      > "$dir/proposer.log" 2>&1 < /dev/null &
  else
    "$CLAUDE_BIN" -p "$prompt" ${CLAUDE_MODEL:+--model "$CLAUDE_MODEL"} --max-turns "$MAX_TURNS" \
      --allowedTools "Read" "Glob" "Grep" "Write(src/meta_harness/candidates/**)" "Edit(src/meta_harness/candidates/**)" \
        "Write($dir/**)" "Bash(.venv/bin/python src/meta_harness/lint.py:*)" \
        "Bash(.venv/bin/python src/meta_harness/frontier.py:*)" "Bash(cp -r src/meta_harness/candidates/:*)" \
        "Bash(ls:*)" "Bash(mkdir -p src/meta_harness/candidates/:*)" \
      > "$dir/proposer.log" 2>&1 < /dev/null &
  fi
  proposer=$!
  state propose "$proposer"
  wait "$proposer" || echo "  proposer exited with an error; see $dir/proposer.log"
  state propose
  # The proposer's own write of candidates.txt was refused by the permission rules on 2026-11-28; the
  # iteration's history entry (frontier.py log, an allowed command) names the same candidates.
  if [[ ! -s "$dir/candidates.txt" ]]; then
    $PY -c 'import json,sys; e=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; e=[x for x in e if x["iteration"]==int(sys.argv[2])]; print("\n".join(e[-1]["candidates"]) if e else "")' \
      "$BASE/history.jsonl" "$k" > "$dir/candidates.txt" 2>/dev/null || true
    [[ -s "$dir/candidates.txt" ]] && echo "  candidates.txt taken from history.jsonl: $(tr '\n' ' ' < "$dir/candidates.txt")"
  fi
  [[ -s "$dir/candidates.txt" ]] || { echo "  no candidates.txt and no history entry for iteration $k; stopping."; break; }
  stopped && break
  evaluate_iteration "$k" || { echo "  iteration $k could not be evaluated; stopping."; break; }
done
echo "== loop end $(date -u +%FT%TZ)"
