#!/bin/bash
# Experiments 1-5 with one Claude model, from the model runs to the comparison tables, detached from the terminal so it
# survives logging off:
#   setsid nohup harness/run_model.sh <key> > /dev/null 2>&1 < /dev/null &      (key: opus55 | sonnet55 | haiku55,
#   or a repeat run <model>/repeats/r<k>, whose results go to <experiment>/<model>/repeats/r<k>/)
# Progress: harness/logs/run_<key>.log. Each experiment's console output: <experiment>/<key>/runs/console.log.
set -u
KEY=$1
cd "$(dirname "$0")/.." || exit 1
export CLAUDE_EXEC_MODEL_KEY=$KEY
mkdir -p harness/logs
LOG=harness/logs/run_${KEY//\//_}.log
log() { echo "[$(date -Iseconds)] $*" >> "$LOG"; }
for d in exp1_which_game exp2_diffusion exp3_language exp4_fix_car exp5_write_from_scratch; do
    if [ -n "$(ls -A "$d/$KEY/runs" 2>/dev/null)" ]; then      # never mix a new run into an old one
        log "refused: $d/$KEY/runs already holds a run; move it away to run again"; exit 1
    fi
done
log "start: Experiments 1-5 with $KEY (pid $$)"

declare -A PIDS
for e in exp1:exp1_which_game exp2:exp2_diffusion exp4:exp4_fix_car exp5:exp5_write_from_scratch; do
    name=${e%%:*}; dir=${e#*:}
    mkdir -p "$dir/$KEY/runs"
    python3 harness/oneshot.py "$name" >> "$dir/$KEY/runs/console.log" 2>&1 &
    PIDS[$name]=$!
done
mkdir -p "exp3_language/$KEY/runs"
python3 exp3_language/opus55/code/driver.py >> "exp3_language/$KEY/runs/console.log" 2>&1 &
PIDS[exp3]=$!

for name in "${!PIDS[@]}"; do              # wait on our own children by pid (never by searching process names)
    wait "${PIDS[$name]}"
    log "$name finished (exit $?)"
done

log "post-processing (audit, scoring, evaluation)"
python3 harness/postprocess.py "$KEY" >> "$LOG" 2>&1
log "post-processing exit $?"
python3 harness/compare.py >> "$LOG" 2>&1
log "comparison tables exit $?"
log "done"
