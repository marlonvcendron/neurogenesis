cd "$(dirname "$0")/.." || exit 1

PY=${PY:-$HOME/.miniconda3/envs/neurogenesis/bin/python}
SEEDS=${SEEDS:-$(seq 1 50)}
CONDITIONS=${CONDITIONS:-"control 0.5 1.0"}
TRIALS=${TRIALS:-2}
ROOT=${ROOT:-network_realizations}
SKIP_CONN=${SKIP_CONN:-1}  # 0: load the stored connectivity, so only the Poisson trains change with the seed
STOP_AT=${STOP_AT:-}  # HH:MM; no new realization is started after this time (empty: no limit)

LOG_DIR="res/$ROOT/logs"
mkdir -p "$LOG_DIR"

stop_ts=""
if [ -n "$STOP_AT" ]; then
  stop_ts=$(date -d "$STOP_AT" +%s)
  # A time earlier than now refers to tomorrow
  [ "$stop_ts" -le "$(date +%s)" ] && stop_ts=$(date -d "tomorrow $STOP_AT" +%s)
fi

dirname_for() {
  if [ "$1" = "control" ]; then echo "control_ca3"; else echo "neurogenesis_$1_ca3"; fi
}

n_done() {
  local n=0 t p
  for ((t = 0; t < TRIALS; t++)); do
    for ((p = 0; p < 10; p++)); do
      [ -f "res/$ROOT/seed_$1/$2_trial_${t}_pattern_${p}/patterns.h5" ] && n=$((n + 1))
    done
  done
  echo $n
}

echo "$(date '+%F %T') start: seeds [$(echo $SEEDS)], conditions [$CONDITIONS], $TRIALS pattern sets, stop at ${STOP_AT:-none}"

for seed in $SEEDS; do
  if [ -n "$stop_ts" ] && [ "$(date +%s)" -ge "$stop_ts" ]; then
    echo "$(date '+%F %T') stop time reached before seed $seed"
    break
  fi
  for cond in $CONDITIONS; do
    name=$(dirname_for "$cond")
    if [ "$(n_done "$seed" "$name")" -eq $((TRIALS * 10)) ]; then
      echo "$(date '+%F %T') seed $seed $cond: already done"
      continue
    fi
    args=(--trials "$TRIALS" --prefix "$ROOT/seed_$seed" --network-seed "$seed")
    [ "$SKIP_CONN" = 1 ] && args+=(--skip-conn)
    if [ "$cond" = "control" ]; then args+=(--no-neurogenesis); else args+=("--igc-conn=$cond"); fi
    "$PY" -m main "${args[@]}" > "$LOG_DIR/seed_${seed}_${cond}.log" 2>&1
    rc=$?
    echo "$(date '+%F %T') seed $seed $cond: exit $rc, $(n_done "$seed" "$name")/$((TRIALS * 10)) patterns"
  done
done

echo "$(date '+%F %T') finished"
