#!/usr/bin/env bash
# Banco di misura P100: velocità (llama-bench) e correttezza (llama-perplexity) su 1, 2 e 4 schede.
# Uso:  p100/bench.sh <cartella build> [etichetta] [regex dei test da eseguire]
# Es.:  p100/bench.sh build base
#       p100/bench.sh build allreduce '27b|moe'
# Regole termiche: attesa sotto TCOOL prima di ogni test, abort a TMAX.
# Topologia: GPU 0,1 sul socket 0, GPU 2,3 sul socket 1. I test a 1-2 schede usano 2,3 e il nodo NUMA 1.
set -uo pipefail

BUILD=$(realpath "${1:?cartella build}")
LABEL=${2:-run}
FILTER=${3:-.}
TMAX=${TMAX:-80}
TCOOL=${TCOOL:-50}
OUT=${OUT:-$HOME/p100-bench/results/$(date +%Y%m%d-%H%M%S)-$LABEL}

M8B=/mnt/modelli-ai/p100-models/llama8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
M27B=/mnt/modelli-ai/qwen38-27b/Qwen3.8-27B-UD-Q5_K_M.gguf
MMOE=/mnt/modelli-ai/hidra-30b/HIDra-30B-A3B-Q5_K_M.gguf
MINK=/mnt/vmssd/modelli-ai/inkling2-mini/Inkling-2-Mini-UD-Q8_K_XL.gguf
# Inkling ha 48 posizioni ma solo le prime 24 hanno pesi: -ts le ribilancia; ubatch piccolo per i buffer di calcolo
INK_ARGS="-b 512 -ub 128"
WIKI=$HOME/p100-bench/data/wikitext-2-raw/wiki.test.raw

# nome | GPU | strumento | argomenti
TESTS=(
  "8b-1gpu|2|bench|-m $M8B"
  "27b-2gpu-layer|2,3|bench|-m $M27B -sm layer"
  "27b-2gpu-tensor|2,3|bench|-m $M27B -sm tensor"
  "27b-4gpu-layer|0,1,2,3|bench|-m $M27B -sm layer"
  "27b-4gpu-tensor|0,1,2,3|bench|-m $M27B -sm tensor"
  "moe-2gpu-layer|2,3|bench|-m $MMOE -sm layer"
  "moe-4gpu-layer|0,1,2,3|bench|-m $MMOE -sm layer"
  "moe-4gpu-tensor|0,1,2,3|bench|-m $MMOE -sm tensor"
  "inkling-2gpu-layer|2,3|bench|-m $MINK -sm layer $INK_ARGS -ts 12/37"
  "inkling-4gpu-layer|0,1,2,3|bench|-m $MINK -sm layer $INK_ARGS -ts 6/6/6/31"
  "ppl-8b-1gpu|2|ppl|-m $M8B"
  "ppl-27b-4gpu-tensor|0,1,2,3|ppl|-m $M27B -sm tensor"
)
BENCH_ARGS="-ngl 99 -fa 1 -p 512,2048 -n 128 -r 3 -o md"
PPL_ARGS="-ngl 99 -fa on -f $WIKI -c 512 --chunks 20"

for b in llama-bench llama-perplexity; do
  [[ -x $BUILD/bin/$b ]] || { echo "manca $BUILD/bin/$b"; exit 1; }
done
mkdir -p "$OUT" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
{ git -C "$(dirname "$0")" log -1 --format='%h %s' 2>/dev/null; "$BUILD/bin/llama-bench" --version 2>&1 | tail -2
  nvidia-smi --query-gpu=index,power.limit --format=csv; } >"$OUT/info.txt"

temp() {  # 999 se nvidia-smi non risponde: meglio fermarsi
  local t; t=$(nvidia-smi -i "$1" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  [[ $t =~ ^[0-9]+$ ]] && echo "$t" || echo 999
}

gpus_free() {  # libere = nessun processo tranne il server di embedding
  local embed; embed=$(systemctl --user show llama-embed -p MainPID --value 2>/dev/null)
  ! systemctl --user is-active --quiet llama-server &&
  [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ' | grep -vx "${embed:-0}") ]]
}

pid=""
trap '[[ -n $pid ]] && kill "$pid" 2>/dev/null' EXIT
trap 'exit 130' INT TERM HUP

run() {  # run <nome> <gpu> <strumento> <argomenti...>
  local name=$1 gpus=$2 tool=$3 g t n; shift 3
  for g in ${gpus//,/ }; do
    n=0; while (( $(temp "$g") > TCOOL )); do
      sleep 10; (( ++n > 90 )) && { echo "GPU $g sopra ${TCOOL}C da 15 min"; exit 3; }
    done
  done
  gpus_free || { echo "STOP: GPU occupate o llama-server attivo, non lancio $name"; exit 1; }
  local numa=(); [[ $gpus != *0* && $gpus != *1* ]] && numa=(numactl -N 1 -m 1)
  local bin=llama-bench extra=$BENCH_ARGS
  [[ $tool == ppl ]] && bin=llama-perplexity extra=$PPL_ARGS
  echo "== $name (GPU $gpus) $(date +%T)"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$gpus "${numa[@]}" "$BUILD/bin/$bin" "$@" $extra >"$OUT/$name.out" 2>"$OUT/$name.err" &
  pid=$!; : >"$OUT/$name.temps"
  while kill -0 "$pid" 2>/dev/null; do
    for g in ${gpus//,/ }; do
      t=$(temp "$g"); echo "$(date +%T) gpu$g ${t}C" >>"$OUT/$name.temps"
      (( t >= TMAX )) && { echo "ABORT: GPU $g a ${t}C"; kill "$pid"; wait "$pid"; exit 2; }
    done
    sleep 5
  done
  wait "$pid"; echo "   exit $?"; pid=""
}

for line in "${TESTS[@]}"; do
  IFS='|' read -r name gpus tool args <<<"$line"
  [[ $name =~ $FILTER ]] || continue
  # shellcheck disable=SC2086
  run "$name" "$gpus" "$tool" $args
done

{ echo "# $LABEL"; cat "$OUT/info.txt"
  for f in "$OUT"/*.out; do
    n=$(basename "$f" .out); echo; echo "## $n"
    if [[ $n == ppl-* ]]; then grep -hE 'Final estimate' "$f" "${f%.out}.err"; else grep '^|' "$f"; fi
    echo "temperatura max: $(awk '{gsub("C","",$3); if($3+0>m)m=$3+0} END{print m}' "${f%.out}.temps")C"
  done; } >"$OUT/summary.md"
echo "Risultati: $OUT/summary.md"
