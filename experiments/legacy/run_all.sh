#!/usr/bin/env bash
#
# LEGACY (kept, not rerun): the one-time pipeline that produced the stored simulation results
# (results_20261214_034945.tar.gz), with the original runners in this folder. Use main.py instead.
#
# Run the simulation studies one after another on a many-core Linux machine.
#
#   experiments/legacy/run_all.sh                     ZIA, BDA-P and BDA-U with the exact method (minutes)
#   experiments/legacy/run_all.sh --with-samplers     also the paper's samplers: Gibbs for ZIA and BDA-P, NUTS for BDA-U
#   experiments/legacy/run_all.sh --generate-missing  create missing BDA-P / BDA-U input folders with make_inputs.py (seeded)
#                                    (ZIA inputs are always created when missing)
#   experiments/legacy/run_all.sh --shutdown          power the machine off when everything has finished
#   experiments/legacy/run_all.sh --no-venv           use the current Python instead of creating .venv
#
# Leave it running after you log out:
#   nohup ./run_all.sh --with-samplers > /dev/null 2>&1 &
#   tail -f logs/latest.log
#
# Optional environment variables:
#   WORKERS=32       number of worker processes (default: every CPU available)
#   ITERATIONS=10000 iterations per chain for the samplers
#   LIMIT=3          only the first N files per folder: a quick end-to-end check
#   PYTHON=python3   interpreter used to create the virtual environment
#
# Every study writes results as it goes, so if the machine stops, running the
# same command again continues where it left off. At the end, results and logs
# are packed into results_<time>.tar.gz for download.

set -uo pipefail
cd "$(dirname "$0")/../.."                 # the repository root

WITH_SAMPLERS=0; GENERATE=0; SHUTDOWN=0; USE_VENV=1
for arg in "$@"; do
  case "$arg" in
    --with-samplers)    WITH_SAMPLERS=1 ;;
    --generate-missing) GENERATE=1 ;;
    --shutdown)         SHUTDOWN=1 ;;
    --no-venv)          USE_VENV=0 ;;
    -h|--help)          sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $arg (see --help)"; exit 2 ;;
  esac
done

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/run_all_${STAMP}.log"
ln -sf "run_all_${STAMP}.log" logs/latest.log
exec > >(tee -a "$LOG") 2>&1

RUN_ARGS=()
[ -n "${WORKERS:-}" ] && RUN_ARGS+=(--workers "$WORKERS")
[ -n "${LIMIT:-}" ]   && RUN_ARGS+=(--limit "$LIMIT")
SAMPLER_ARGS=(--iterations "${ITERATIONS:-10000}")
SUFFIX=""; [ -n "${LIMIT:-}" ] && SUFFIX="_limit${LIMIT}"      # keep test runs apart from real ones

FAILED=()
START=$(date +%s)

step() {                       # step "label" command...   (a failure is recorded, the run continues)
  local label="$1"; shift
  local t0; t0=$(date +%s)
  echo
  echo "=== $(date '+%Y-%m-%d %H:%M:%S')  START  $label"
  if "$@"; then
    echo "=== $(date '+%Y-%m-%d %H:%M:%S')  DONE   $label  ($(( ($(date +%s) - t0) / 60 )) min)"
  else
    echo "=== $(date '+%Y-%m-%d %H:%M:%S')  FAILED $label"
    FAILED+=("$label")
  fi
}

have_inputs() {                # have_inputs <model>: true if both lambda folders hold inspection files
  local model="$1" size dir found
  for size in small large; do
    found=0
    for dir in "data/simulated/$model/Inputs_$size" "data/simulated/$model/Input_$size"; do
      if [ -d "$dir" ] && [ -n "$(find "$dir" -maxdepth 1 -name 'Inspections_*' -print -quit)" ]; then found=1; fi
    done
    [ "$found" -eq 1 ] || return 1
  done
}

ensure_inputs() {              # ensure_inputs <model>: generate when asked to, otherwise report
  local model="$1"
  have_inputs "$model" && return 0
  if [ "$GENERATE" -eq 1 ]; then
    step "generate $model inputs" python experiments/one_time/make_inputs.py --model "$model" --format csv --overwrite
    have_inputs "$model"
  else
    echo
    echo "--- $model: no input files in data/simulated/$model/Inputs_small and Inputs_large; study skipped."
    echo "    Copy the folders there, or rerun with --generate-missing."
    FAILED+=("$model inputs missing")
    return 1
  fi
}

echo "Run started $(date) on $(hostname): $(nproc 2>/dev/null || echo '?') CPUs"
echo "Options: with-samplers=$WITH_SAMPLERS generate-missing=$GENERATE workers=${WORKERS:-all} limit=${LIMIT:-none}"

# ---------------------------------------------------------------- environment
if [ "$USE_VENV" -eq 1 ]; then
  if [ ! -d .venv ]; then
    step "create virtual environment" "${PYTHON:-python3}" -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  step "install requirements" python -m pip install --quiet --upgrade pip -r requirements.txt
  # numba compiles the NUTS sampler (far faster); the code also runs without it
  python -m pip install --quiet numba || echo "numba could not be installed: NUTS will use the slower NumPy sampler"
fi
python --version

step "tests" python -m pytest -q tests
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "Setup or tests failed (${FAILED[*]}); nothing was run. See $LOG"
  exit 1
fi

# ---------------------------------------------------------------- ZIA
# The ZIA inputs come from the seeded generator, so they are created here when missing.
if ! have_inputs zia; then
  step "generate ZIA inputs"  python experiments/one_time/make_inputs.py --model zia --format csv --overwrite
fi
if have_inputs zia; then
  step "ZIA study, exact"     python experiments/legacy/run_zia.py --results "results/archive/zia_exact${SUFFIX}" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}
  step "ZIA analysis"         python experiments/legacy/analyze_zia.py --results "results/archive/zia_exact${SUFFIX}"
fi

# ---------------------------------------------------------------- BDA-P
if ensure_inputs bdap; then
  step "BDA-P study, exact"   python experiments/legacy/run_bdap.py --results "results/archive/bdap_exact${SUFFIX}" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}
  step "BDA-P analysis"       python experiments/legacy/analyze_bdap.py --results "results/archive/bdap_exact${SUFFIX}"
fi

# ---------------------------------------------------------------- BDA-U
if ensure_inputs bdau; then
  step "BDA-U study, exact"   python experiments/legacy/run_bdau.py --results "results/archive/bdau_exact${SUFFIX}" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}
  step "BDA-U analysis"       python experiments/legacy/analyze_bdau.py --results "results/archive/bdau_exact${SUFFIX}"
  step "BDA-U trace figure"   python experiments/one_time/fig_bdau_sampler_traces.py
fi

# ---------------------------------------------------------------- the paper's samplers (long)
if [ "$WITH_SAMPLERS" -eq 1 ]; then
  if have_inputs zia; then
    step "ZIA study, Gibbs"   python experiments/legacy/run_zia.py --method gibbs --results "results/archive/zia_gibbs${SUFFIX}" \
                                "${SAMPLER_ARGS[@]}" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}
    step "ZIA Gibbs analysis" python experiments/legacy/analyze_zia.py --results "results/archive/zia_gibbs${SUFFIX}"
  fi
  if have_inputs bdau; then
    step "BDA-U study, NUTS"  python experiments/legacy/run_bdau.py --method nuts --results "results/archive/bdau_nuts${SUFFIX}" \
                                "${SAMPLER_ARGS[@]}" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}
    step "BDA-U NUTS analysis" python experiments/legacy/analyze_bdau.py --results "results/archive/bdau_nuts${SUFFIX}"
  fi
  if have_inputs bdap; then
    step "BDA-P study, Gibbs" python experiments/legacy/run_bdap.py --method gibbs --results "results/archive/bdap_gibbs${SUFFIX}" \
                                "${SAMPLER_ARGS[@]}" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}
    step "BDA-P Gibbs analysis" python experiments/legacy/analyze_bdap.py --results "results/archive/bdap_gibbs${SUFFIX}"
  fi
fi

# ---------------------------------------------------------------- wrap up
ARCHIVE="results_${STAMP}.tar.gz"
tar -czf "$ARCHIVE" results logs 2>/dev/null && echo && echo "Results and logs packed into $ARCHIVE"

echo
echo "Finished $(date), total $(( ($(date +%s) - START) / 60 )) min."
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "Steps with problems:"; printf '  - %s\n' "${FAILED[@]}"
  STATUS=1
else
  echo "All steps completed."
  STATUS=0
fi

if [ "$SHUTDOWN" -eq 1 ]; then
  echo "Shutting down in 1 minute (cancel with: sudo shutdown -c)."
  sudo shutdown -h +1
fi
exit "$STATUS"
