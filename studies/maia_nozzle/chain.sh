#!/bin/bash
# The remaining steps in order; safe to start again after a restart (finished
# shapes are kept, half-finished ones are cleared by hand first).
#   nohup ./chain.sh >> work/after.log 2>&1 &
cd "$(dirname "$0")"
marks=work/done; mkdir -p $marks
step() { [ -f $marks/$1 ] && return; local m=$1; shift; "$@" && touch $marks/$m && echo "${m}_DONE $(date)" || { echo "${m}_FAILED"; exit 1; }; }
refine() { python3 collimate_bo.py run --budget 40 && python3 collimate_bo.py report; }
best() { python3 -c "
import json;print(*[e['tag'] for e in json.load(open('results/collimate_bo.json'))['ranked'][:2]])"; }
cones() { CONE=8 python3 collimate.py run $T & p=$!; CONE=7 python3 collimate.py run $T && wait $p \
          && CONE=8 python3 collimate.py table && CONE=7 python3 collimate.py table; }
fresh_run() { python3 collimate.py run k4geo e030 $T && python3 collimate.py table; }
full() { python3 winner.py full $W && python3 winner.py maps $W; }
step REFINE refine
T=$(best); W=${T%% *}; echo "best: $T"
step CONES cones
step SOURCE python3 ir_source.py --decays 4000 --seed 777 -o work/source_fresh
step STAGEA env DECAYS=fresh python3 collimate.py stageA
step STAGE env DECAYS=fresh python3 collimate.py stage
export DECAYS=fresh; step FRESH fresh_run; unset DECAYS
step FULL full
step HP python3 winner.py hp $W
