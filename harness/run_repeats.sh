#!/bin/bash
# Repeat runs of Experiments 1-5 for one Claude model, one after another, to measure the run-to-run spread:
#   setsid nohup harness/run_repeats.sh <model> r2 r3 > /dev/null 2>&1 < /dev/null &
# Each repeat goes to <experiment>/<model>/repeats/<r>/ (harness/run_model.sh <model>/repeats/<r>).
set -u
cd "$(dirname "$0")/.." || exit 1
MODEL=$1; shift
for r in "$@"; do
    harness/run_model.sh "$MODEL/repeats/$r"
done
