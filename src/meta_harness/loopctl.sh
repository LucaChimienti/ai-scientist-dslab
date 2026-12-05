#!/usr/bin/env bash
# Control a running meta-harness loop through data/meta_harness/loop_state.json (written by loop.sh).
#
#   src/meta_harness/loopctl.sh status   host, PID, phase, iteration, child PIDs; whether it is alive
#   src/meta_harness/loopctl.sh stop     soft stop: create the STOP file; the loop ends after the current phase
#   src/meta_harness/loopctl.sh kill     stop now: SIGTERM to the loop's whole process group (runners and the
#                                        proposer included), then SIGKILL after 30 s if anything is left
#
# `kill` only acts on the host the loop runs on, and only if the recorded PID is still a loop.sh process,
# so a reused PID or a stale state file never kills something else. Finished problems and grades are kept;
# the next `loop.sh N` resumes the cut-off iteration (see loop.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
STATE=data/meta_harness/loop_state.json
[[ -s "$STATE" ]] || { echo "No $STATE: the loop has not been started (or the state was removed)."; exit 1; }

field() { .venv/bin/python -c 'import json,sys; v=json.load(open(sys.argv[1]))[sys.argv[2]]; print(",".join(map(str,v)) if isinstance(v,list) else v)' "$STATE" "$1"; }
HOST=$(field host); PID=$(field pid); PGID=$(field pgid); PHASE=$(field phase)

alive() {  # on the loop's host: is PID still a bash running loop.sh? (the script path must be an argument
  # of its own, not just text inside some other command line)
  [[ "$(hostname)" == "$HOST" ]] && [[ -r "/proc/$PID/cmdline" ]] && \
    tr '\0' '\n' < "/proc/$PID/cmdline" | head -3 | grep -qE '(^|/)meta_harness/loop\.sh$'
}

case "${1:-status}" in
  status)
    cat "$STATE"
    if [[ "$(hostname)" != "$HOST" ]]; then
      echo "This is $(hostname); the loop runs on $HOST. Run loopctl.sh there to check or kill it."
    elif alive; then
      echo "ALIVE: loop PID $PID (process group $PGID), phase $PHASE."
      ps -o pid,etime,args -p "$(pgrep -d, -g "$PGID")" | cut -c1-140
    else
      echo "NOT RUNNING: PID $PID is not a loop.sh process (last phase: $PHASE)."
    fi
    [[ -e "$(field stop_file)" ]] && echo "STOP file present: the loop ends after its current phase."
    ;;
  stop)
    touch "$(field stop_file)"
    echo "Created $(field stop_file): the loop ends after its current phase ($PHASE)."
    ;;
  kill)
    [[ "$(hostname)" == "$HOST" ]] || { echo "The loop runs on $HOST, this is $(hostname): run loopctl.sh kill there." >&2; exit 1; }
    alive || { echo "PID $PID is not a running loop.sh; nothing to kill (last phase: $PHASE)."; exit 0; }
    echo "Sending SIGTERM to process group $PGID (loop PID $PID, phase $PHASE)."
    kill -TERM -- "-$PGID"
    for _ in $(seq 30); do
      pgrep -g "$PGID" >/dev/null || { echo "Stopped."; exit 0; }
      sleep 1
    done
    echo "Still running after 30 s; sending SIGKILL to process group $PGID."
    kill -KILL -- "-$PGID" 2>/dev/null || true
    ;;
  *) echo "usage: $0 status|stop|kill" >&2; exit 2 ;;
esac
