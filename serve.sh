#!/usr/bin/env bash
# serve.sh: Qwen4-35B-A3B with llama.cpp and MTP on, checked before and after it starts. The presets are measured on a
# 24 GB card, and on more memory --model and --ctx take any quant and window (CUDA, Vulkan and ROCm tested).
#
#   ./serve.sh               fast: 131,072 window, f16 cache, MTP on (the default)
#   ./serve.sh long          278,528 window, q4_0 cache, MTP on
#   ./serve.sh max           462,848 window, q4_0 cache, MTP off (it doesn't fit there)
#   ./serve.sh 1m            1,048,576 window, q4_0 cache, 16 expert layers in system RAM, MTP off
#   ./serve.sh --no-mtp      the same preset with MTP off: the baseline for probe.py
#
# Options: --no-mtp, --n-max N (default 2), --no-bs, --ctx N, --kv f16|q8_0|q4_0, --host H (default 127.0.0.1),
#          --port N (default 8080), --model PATH (a quant's folder or its first .gguf shard), -- <more llama-server args>
# Env: LLAMA_SERVER (path to llama-server), QWEN4_MODEL (same as --model), QWEN4_LOG_DIR (default ~/.cache/qwen4-35b-mtp)
#
# Token sampling runs on the GPU (-bs) when llama-server has the flag, --no-bs keeps it on the CPU. Requests that carry
# a grammar (tool calls, JSON schemas) sample on the CPU either way, llama.cpp decides that per request. If a start
# with -bs fails for any reason other than memory, it tries again without it.
#
# Before the start it checks the engine (llama-server found, knows draft-mtp, sees a GPU) and the model (every shard).
# After the start it waits for /health and sends one real request, because one step past the VRAM ceiling the server
# can load fine and then die on its first request. When the GPU runs out of memory, or MTP's buffer lands in system RAM,
# the window steps down 4,096 tokens and it tries again, up to 8 times.
set -u -o pipefail

die() { printf 'serve.sh: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }
num() { local n=$1 out=''; while [ ${#n} -gt 3 ]; do out=",${n:${#n}-3}$out"; n=${n:0:${#n}-3}; done; printf '%s' "$n$out"; }

HERE=$(cd "$(dirname "$0")" && pwd)
PRESET=fast MTP=1 NMAX=2 BSAMP=1 CTX='' KV='' HOST=127.0.0.1 PORT=8080
EXTRA=()
MODEL=${QWEN4_MODEL:-$HERE/qwen4/UD-IQ4_XS}
LOGDIR=${QWEN4_LOG_DIR:-$HOME/.cache/qwen4-35b-mtp}

while [ $# -gt 0 ]; do
  case $1 in
    fast|long|max|1m) PRESET=$1 ;;
    --no-mtp) MTP=0 ;;
    --no-bs) BSAMP=0 ;;
    --n-max) NMAX=${2:?--n-max needs a number}; shift ;;
    --ctx) CTX=${2:?--ctx needs a number}; shift ;;
    --kv) KV=${2:?--kv needs f16, q8_0 or q4_0}; shift ;;
    --host) HOST=${2:?--host needs an address}; shift ;;
    --port) PORT=${2:?--port needs a number}; shift ;;
    --model) MODEL=${2:?--model needs a path}; shift ;;
    -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) die "unknown argument: $1 (see ./serve.sh --help)" ;;
  esac
  shift
done

case $PRESET in
  fast) DEF_CTX=131072 DEF_KV=f16 ;;
  long) DEF_CTX=278528 DEF_KV=q4_0 ;;
  max) DEF_CTX=462848 DEF_KV=q4_0 MTP=0 ;;
  1m) DEF_CTX=1048576 DEF_KV=q4_0 MTP=0; EXTRA=(--n-cpu-moe 16 ${EXTRA[@]+"${EXTRA[@]}"}) ;;
esac
CTX=${CTX:-$DEF_CTX}
KV=${KV:-$DEF_KV}
case $KV in f16|q8_0|q4_0) ;; *) die "--kv takes f16, q8_0 or q4_0, not $KV" ;; esac
case "$CTX$NMAX$PORT" in *[!0-9]*) die "--ctx, --n-max and --port take whole numbers" ;; esac

# engine: llama-server that knows draft-mtp and sees a GPU
SRV=${LLAMA_SERVER:-}
if [ -z "$SRV" ]; then
  for c in "$(command -v llama-server 2>/dev/null)" "$HERE/llama.cpp/build/bin/llama-server" "$HOME/llama.cpp/build/bin/llama-server"; do
    if [ -n "$c" ] && [ -x "$c" ]; then SRV=$c; break; fi
  done
fi
command -v curl >/dev/null || die "serve.sh needs curl"
[ -n "$SRV" ] && [ -x "$SRV" ] || die "llama-server not found: put it on PATH or set LLAMA_SERVER=/path/to/llama-server (llama.cpp b12969 or newer)"
HELP=$("$SRV" --help 2>&1)
grep -q 'draft-mtp' <<<"$HELP" && grep -q -- '--spec-draft-n-max' <<<"$HELP" \
  || die "$SRV has no draft-mtp, so it predates MTP support: update llama.cpp to b12969 or newer"
BS=()
[ "$BSAMP" = 1 ] && grep -q -- '--backend-sampling' <<<"$HELP" && BS=(-bs)
VER=$("$SRV" --version 2>&1 | grep -m1 -oE 'build [0-9]+, commit [0-9a-f]+' || true)
DEVS=$("$SRV" --list-devices 2>&1 || true)
GPU=$(grep -E '^[[:space:]]*(CUDA|ROCm|HIP|Vulkan|MTL|SYCL|CANN|GPUOpenCL)[0-9]*:' <<<"$DEVS" | sed -E 's/^[[:space:]]+//')
[ -n "$GPU" ] || die "llama-server sees no GPU (a CPU-only build?). --list-devices printed: $(tr '\n' ' ' <<<"$DEVS")"
FREE=$(grep -oE '[0-9]+ MiB free' <<<"$GPU" | awk '{s += $1} END {print s + 0}')

# model: a folder resolves to the one quant in it (or one folder down), then every shard has to be there
firsts() {  # the first shard (or single-file model) of each quant directly in folder $1
  local f
  for f in "$1"/*.gguf; do
    [ -f "$f" ] || continue
    case ${f##*/} in
      mtp-*|dflash-*|mmproj*) ;;                  # drafter heads and vision projectors, not the model
      *-00001-of-*.gguf) printf '%s\n' "$f" ;;
      *-[0-9][0-9][0-9][0-9][0-9]-of-*.gguf) ;;   # the later shards
      *) printf '%s\n' "$f" ;;
    esac
  done
}
if [ -d "$MODEL" ]; then
  D=${MODEL%/}
  FOUND=$(firsts "$D")
  [ -n "$FOUND" ] || FOUND=$(for sub in "$D"/*/; do firsts "${sub%/}"; done)
  case $(printf '%s' "$FOUND" | grep -c '') in
    0) MODEL=$D ;;
    1) MODEL=$FOUND ;;
    *) die "more than one model under $D, pick one with --model:
$FOUND" ;;
  esac
fi
[ -f "$MODEL" ] || die "no model at $MODEL
  get it with:  hf download unsloth/Qwen4-35B-A3B-GGUF --include \"UD-IQ4_XS/*\" --local-dir qwen4
  or point --model (or QWEN4_MODEL) at a quant's folder or its first .gguf shard"
case $MODEL in
  *-00001-of-*.gguf)
    LAST=${MODEL##*-00001-of-}; LAST=${LAST%.gguf}
    case $LAST in [0-9][0-9][0-9][0-9][0-9]) ;; *) die "can't read the shard count from $MODEL" ;; esac
    i=2
    while [ "$i" -le $((10#$LAST)) ]; do
      SHARD=$(printf '%s-%05d-of-%s.gguf' "${MODEL%-00001-of-*}" "$i" "$LAST")
      [ -f "$SHARD" ] || die "shard $i of $((10#$LAST)) isn't next to the first: $SHARD"
      i=$((i + 1))
    done ;;
esac
# the VRAM floor is measured for the default quant only: UD-IQ4_XS puts 18,656 MiB of weights on the GPU
case ${MODEL##*/} in
  *UD-IQ4_XS*)
    if [ "$FREE" -gt 0 ] && [ "$FREE" -lt 20000 ]; then
      die "only $FREE MiB of VRAM free: the weights take 18,656 MiB before any context, so this needs a 24 GB card with little else on it"
    fi ;;
esac

(exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && die "port $PORT is already taken, pick another with --port"
mkdir -p "$LOGDIR" || die "can't write logs to $LOGDIR"

SPEC=()
[ "$MTP" = 1 ] && SPEC=(--spec-type draft-mtp --spec-draft-n-max "$NMAX")
case $HOST in 0.0.0.0|127.0.0.1|localhost|::) URL=http://127.0.0.1:$PORT ;; *) URL=http://$HOST:$PORT ;; esac
PID='' LOG='' TAILPID=''
cleanup() {
  if [ -n "$TAILPID" ]; then kill "$TAILPID" 2>/dev/null; TAILPID=''; fi
  if [ -n "$PID" ]; then kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; PID=''; fi
}
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

# one start at window $1: 0 = serving, 1 = out of GPU memory (try smaller); anything else ends the script
try() {
  local c=$1 i r
  LOG="$LOGDIR/serve_${PRESET}_$([ "$MTP" = 1 ] && echo "mtp$NMAX" || echo nomtp)_c${c}_$(date +%Y%m%d_%H%M%S).log"
  "$SRV" -m "$MODEL" -a qwen4-35b-a3b -ngl 99 -fa on -c "$c" -ctk "$KV" -ctv "$KV" --parallel 1 --fit off \
    ${SPEC[@]+"${SPEC[@]}"} ${BS[@]+"${BS[@]}"} --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --host "$HOST" --port "$PORT" \
    ${EXTRA[@]+"${EXTRA[@]}"} >"$LOG" 2>&1 &
  PID=$!
  for i in $(seq 1 600); do
    kill -0 "$PID" 2>/dev/null || break
    curl -sf -m 5 "$URL/health" >/dev/null && break
    sleep 1
  done
  if kill -0 "$PID" 2>/dev/null; then
    curl -sf -m 5 "$URL/health" >/dev/null || die "no /health after 10 minutes, see $LOG"
    if grep -q 'h_nextn rows to host memory' "$LOG"; then
      cleanup; say "  MTP's h_nextn buffer didn't fit in VRAM (llama.cpp would keep it in system RAM)"; return 1
    fi
    r=$(curl -s -m 300 "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"messages":[{"role":"user","content":"Say hi in five words."}],"max_tokens":32,"reasoning_effort":"off"}')
    sleep 1
    if kill -0 "$PID" 2>/dev/null; then
      grep -q '"choices"' <<<"$r" && return 0
      if [ ${#BS[@]} -gt 0 ]; then
        cleanup; BS=(); say "  the first reply with -bs wasn't a chat completion, trying again without -bs"; return 2
      fi
      die "the server is up but its first reply wasn't a chat completion: $r (log: $LOG)"
    fi
  fi
  wait "$PID" 2>/dev/null; PID=''
  grep -qi 'unknown model architecture' "$LOG" && die "this llama.cpp can't load qwen4: update to b12969 or newer (log: $LOG)"
  grep -qiE 'out of memory|failed to allocate|resource allocation failed|cublasCreate|OutOfMemory|OutOfDeviceMemory' "$LOG" && return 1
  if [ ${#BS[@]} -gt 0 ]; then
    tail -n 5 "$LOG" >&2; BS=(); say "  llama-server stopped with -bs, trying again without it"; return 2
  fi
  tail -n 20 "$LOG" >&2
  die "llama-server stopped without a memory error, see $LOG"
}

say "engine  $SRV${VER:+ ($VER)}"
while IFS= read -r g; do say "gpu     $g"; done <<<"$GPU"
say "model   $MODEL"
for step in 0 1 2 3 4 5 6 7 8; do
  say "start   window $(num "$CTX"), $KV cache, MTP $([ "$MTP" = 1 ] && echo "on (n-max $NMAX)" || echo off), sampling on the $([ ${#BS[@]} -gt 0 ] && echo "GPU (-bs)" || echo CPU)$([ ${#EXTRA[@]} -gt 0 ] && echo ", extra: ${EXTRA[*]}")"
  try "$CTX"; rc=$?
  if [ "$rc" = 0 ]; then
    say ""
    say "serving qwen4-35b-a3b at http://$HOST:$PORT/v1 (OpenAI compatible), window $(num "$CTX")"
    say "  speed check: python3 $HERE/probe.py $URL"
    say "  log: $LOG"
    say "  Ctrl+C stops it"
    say ""
    tail -n 0 -f "$LOG" &
    TAILPID=$!
    wait "$PID"
    PID=''
    say "llama-server exited, see $LOG"
    exit 0
  fi
  [ "$rc" = 2 ] && continue
  [ "$step" = 8 ] && die "still out of GPU memory at $(num "$CTX"): free some VRAM (nvidia-smi or amd-smi shows what holds it) or pick a smaller --ctx"
  CTX=$((CTX - 4096))
  [ "$CTX" -ge 4096 ] || die "out of GPU memory even at a tiny window: free some VRAM (nvidia-smi or amd-smi shows what holds it)"
  say "  out of GPU memory, stepping the window down to $(num "$CTX")"
  sleep 2
done
