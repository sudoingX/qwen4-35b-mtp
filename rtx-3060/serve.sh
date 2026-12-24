#!/usr/bin/env bash
# serve.sh: Qwen4-35B-A3B on a 12 GB RTX 3060 with the patched llama.cpp from rtx-3060/build.sh, MTP on. The experts
# live in system RAM and the MoE cache keeps the ones in use on the card, so it needs about 32 GB of RAM.
#
#   ./rtx-3060/serve.sh           32k: 32,768 window, f16 cache, MTP n-max 4, the fastest chat (the default)
#   ./rtx-3060/serve.sh 256k      262,144 window, q4_0 cache, MTP n-max 2
#   ./rtx-3060/serve.sh 512k      557,056 window (a 524,288-token prompt and room to answer), q4_0 cache, MTP n-max 2
#   ./rtx-3060/serve.sh 1m        1,048,576 window, q4_0 cache, MTP n-max 2
#   ./rtx-3060/serve.sh --uncensored   the uncensored model with any preset (./rtx-3060/download.sh --uncensored gets it)
#   ./rtx-3060/serve.sh --stock   the same preset with every switch off (LLAMA_SERVER=<stock llama-server> runs stock)
#
# Options: --uncensored, --stock, --no-mtp, --n-max N, --threads N (default 8), --no-bs, --cache MIB (the MoE cache on
#          the card, sized to the free VRAM by default), --host H (default 127.0.0.1), --port N (default 8080),
#          --model PATH (a quant's folder or its first .gguf shard), -- <more llama-server args>
# Env: LLAMA_SERVER (default ./llama.cpp-3060/build/bin/llama-server), QWEN4_MODEL (same as --model),
#      QWEN4_LOG_DIR (default ~/.cache/qwen4-35b-mtp)
#
# The presets are measured on a headless RTX 3060 12 GB with 11,962 MiB free. With a monitor on the card there is less
# free, and the MoE cache shrinks by the difference. After the start it waits for /health and sends one real request.
# When the card runs out of memory the cache steps down 512 MiB (to 256 MiB), then the window 16,384 tokens, 8 tries.
set -u -o pipefail

die() { printf 'serve.sh: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }
num() { local n=$1 out=''; while [ ${#n} -gt 3 ]; do out=",${n:${#n}-3}$out"; n=${n:0:${#n}-3}; done; printf '%s' "$n$out"; }

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
REF_FREE=11962
PRESET=32k STOCK=0 MTP=1 NMAX='' CACHE='' THREADS='' BSAMP=1 HOST=127.0.0.1 PORT=8080
EXTRA=()
MODEL=${QWEN4_MODEL:-$ROOT/qwen4/UD-IQ4_XS}
NAME=qwen4-35b-a3b GET='./rtx-3060/download.sh' PICKED=''
LOGDIR=${QWEN4_LOG_DIR:-$HOME/.cache/qwen4-35b-mtp}

while [ $# -gt 0 ]; do
  case $1 in
    32k|256k|512k|1m) PRESET=$1 ;;
    --stock) STOCK=1 ;;
    --uncensored) NAME=qwen4-35b-a3b-uncensored GET='./rtx-3060/download.sh --uncensored' ;;
    --no-mtp) MTP=0 ;;
    --no-bs) BSAMP=0 ;;
    --n-max) NMAX=${2:?--n-max needs a number}; shift ;;
    --cache) CACHE=${2:?--cache needs MiB}; shift ;;
    --threads) THREADS=${2:?--threads needs a number}; shift ;;
    --host) HOST=${2:?--host needs an address}; shift ;;
    --port) PORT=${2:?--port needs a number}; shift ;;
    --model) PICKED=${2:?--model needs a path}; shift ;;
    -h|--help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) die "unknown argument: $1 (see ./rtx-3060/serve.sh --help)" ;;
  esac
  shift
done
# --uncensored serves the folder download.sh fills, and with --model it only names the model in the API
[ "$NAME" = qwen4-35b-a3b ] || MODEL=$ROOT/qwen4-uncensored
MODEL=${PICKED:-$MODEL}

# preset: window, K/V type, n-max, batch, MoE cache MiB on a card with REF_FREE free, draft ubatch past 32K
case $PRESET in
  32k)  CTX=32768   KV=f16  DEF_NMAX=4 UB=''   DEF_CACHE=7424 DRAFT_UB='' ;;
  256k) CTX=262144  KV=q4_0 DEF_NMAX=2 UB=4096 DEF_CACHE=5200 DRAFT_UB=512 ;;
  512k) CTX=557056  KV=q4_0 DEF_NMAX=2 UB=4096 DEF_CACHE=3150 DRAFT_UB=512 ;;
  1m)   CTX=1048576 KV=q4_0 DEF_NMAX=2 UB=2048 DEF_CACHE=500  DRAFT_UB=128 ;;
esac
NMAX=${NMAX:-$DEF_NMAX}
if [ -z "$THREADS" ]; then
  THREADS=$(nproc 2>/dev/null || echo 8)
  [ "$THREADS" -gt 8 ] && THREADS=8
fi
case "$NMAX$PORT$THREADS${CACHE:-0}" in *[!0-9]*) die "--n-max, --port, --threads and --cache take whole numbers" ;; esac

# engine: the patched llama-server, which stock llama.cpp can stand in for with --stock
SRV=${LLAMA_SERVER:-}
if [ -z "$SRV" ]; then
  for c in "$ROOT/llama.cpp-3060/build/bin/llama-server" "$(command -v llama-server 2>/dev/null)"; do
    if [ -n "$c" ] && [ -x "$c" ]; then SRV=$c; break; fi
  done
fi
command -v curl >/dev/null || die "serve.sh needs curl"
[ -n "$SRV" ] && [ -x "$SRV" ] || die "llama-server not found: run ./rtx-3060/build.sh first, or set LLAMA_SERVER=/path/to/llama-server"
HELP=$("$SRV" --help 2>&1)
grep -q 'draft-mtp' <<<"$HELP" || die "$SRV has no draft-mtp: build the branch with ./rtx-3060/build.sh"
grep -q -- '--moe-cache-mib' <<<"$HELP" || die "$SRV has no --moe-cache-mib: build the branch with ./rtx-3060/build.sh"
BS=()
[ "$BSAMP" = 1 ] && grep -q -- '--backend-sampling' <<<"$HELP" && BS=(-bs)
VER=$("$SRV" --version 2>&1 | grep -m1 -oE 'build [0-9]+, commit [0-9a-f]+' || true)

# the card: an NVIDIA GPU with about 12 GB free
command -v nvidia-smi >/dev/null || die "needs nvidia-smi (the NVIDIA driver)"
GPUQ=$(nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
[ -n "$GPUQ" ] || die "nvidia-smi sees no GPU"
GPU_NAME=$(cut -d, -f1 <<<"$GPUQ" | sed 's/^ *//')
FREE=$(cut -d, -f3 <<<"$GPUQ" | tr -d ' ')
[ "$FREE" -ge 9000 ] || die "only $FREE MiB of VRAM free on $GPU_NAME: the presets need about 11,500 MiB (close what holds the card, nvidia-smi shows it)"
if [ -z "$CACHE" ]; then
  CACHE=$DEF_CACHE
  if [ "$FREE" -lt "$REF_FREE" ]; then
    CACHE=$(( (DEF_CACHE - (REF_FREE - FREE)) / 64 * 64 ))
    [ "$CACHE" -lt 256 ] && CACHE=256
  fi
fi

# model: a folder resolves to the one quant in it (or one folder down), then every shard has to be there
firsts() {
  local f
  for f in "$1"/*.gguf; do
    [ -f "$f" ] || continue
    case ${f##*/} in
      mtp-*|dflash-*|mmproj*) ;;
      *-00001-of-*.gguf) printf '%s\n' "$f" ;;
      *-[0-9][0-9][0-9][0-9][0-9]-of-*.gguf) ;;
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
  get it with:  $GET
  or point --model (or QWEN4_MODEL) at a quant's folder or its first .gguf shard"
case $MODEL in
  *-00001-of-*.gguf)
    LAST=${MODEL##*-00001-of-}; LAST=${LAST%.gguf}
    i=2
    while [ "$i" -le $((10#$LAST)) ]; do
      SHARD=$(printf '%s-%05d-of-%s.gguf' "${MODEL%-00001-of-*}" "$i" "$LAST")
      [ -f "$SHARD" ] || die "shard $i of $((10#$LAST)) isn't next to the first: $SHARD"
      i=$((i + 1))
    done ;;
esac

# RAM: the experts stay in system memory, pinned. The server takes about 19 GB after the start and up to 28 GB after
# long prompts (two 32K starts on Dec 23: 22.3 and 27.7 GiB, the 1M preset 25.2 GiB)
MEM_AVAIL=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo 2>/dev/null || echo 0)
[ "$MEM_AVAIL" -gt 0 ] && [ "$MEM_AVAIL" -lt 28000 ] && \
  say "warning: $MEM_AVAIL MiB of RAM available, the server takes about 19 GB after the start and up to 28 GB after long prompts, it may fail or swap"

# switches: env.sh for the patched kernels, or none of them for --stock
for v in $(env | grep -oE '^(GGML_CUDA_KOPT_|GGML_SCHED_KOPT_|LLAMA_KOPT_|LLAMA_DRAFT_|LLAMA_MTP_TWO|LLAMA_SPEC_PROMPT|LLAMA_KPOOL_)[A-Z0-9_]*'); do
  unset "$v"
done
if [ "$STOCK" = 0 ]; then
  if [ -n "$DRAFT_UB" ]; then
    export QWEN4_DRAFT_UB=$DRAFT_UB
    source "$HERE/env.sh" deep || die "can't source $HERE/env.sh"
  else
    source "$HERE/env.sh" || die "can't source $HERE/env.sh"
  fi
fi

(exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && die "port $PORT is already taken, pick another with --port"
mkdir -p "$LOGDIR" || die "can't write logs to $LOGDIR"

SPEC=()
[ "$MTP" = 1 ] && SPEC=(--spec-type draft-mtp --spec-draft-n-max "$NMAX")
BATCH=()
[ -n "$UB" ] && BATCH=(-b "$UB" -ub "$UB")
case $HOST in 0.0.0.0|127.0.0.1|localhost|::) URL=http://127.0.0.1:$PORT ;; *) URL=http://$HOST:$PORT ;; esac
PID='' LOG='' TAILPID=''
cleanup() {
  if [ -n "$TAILPID" ]; then kill "$TAILPID" 2>/dev/null; TAILPID=''; fi
  if [ -n "$PID" ]; then kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; PID=''; fi
}
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

# one start: 0 = serving, 1 = out of GPU memory (try smaller), 2 = try again without -bs; anything else ends the script
try() {
  local i r
  LOG="$LOGDIR/serve3060_${PRESET}_$([ "$STOCK" = 1 ] && echo stock || echo patched)_$([ "$MTP" = 1 ] && echo "mtp$NMAX" || echo nomtp)_c${CTX}_m${CACHE}_$(date +%Y%m%d_%H%M%S).log"
  local cmd=("$SRV" -m "$MODEL" -a "$NAME" -ngl 99 -fa on -c "$CTX" -ctk "$KV" -ctv "$KV" --parallel 1 --fit off --jinja
    ${SPEC[@]+"${SPEC[@]}"} ${BS[@]+"${BS[@]}"} ${BATCH[@]+"${BATCH[@]}"} -t "$THREADS"
    -cmoe -lm none --moe-cache-mib "$CACHE" --moe-cache-cpu-share 0
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --host "$HOST" --port "$PORT" ${EXTRA[@]+"${EXTRA[@]}"})
  { printf '# %s\n' "$([ "$STOCK" = 1 ] && echo "stock: no switches" || echo "$([ -n "$DRAFT_UB" ] && echo "QWEN4_DRAFT_UB=$DRAFT_UB ")source rtx-3060/env.sh$([ -n "$DRAFT_UB" ] && echo " deep")")"
    printf '%q ' "${cmd[@]}"; printf '\n'; } > "$LOG"
  "${cmd[@]}" >>"$LOG" 2>&1 &
  PID=$!
  for i in $(seq 1 1800); do
    kill -0 "$PID" 2>/dev/null || break
    curl -sf -m 5 "$URL/health" >/dev/null && break
    sleep 1
  done
  if kill -0 "$PID" 2>/dev/null; then
    curl -sf -m 5 "$URL/health" >/dev/null || die "no /health after 30 minutes, see $LOG"
    r=$(curl -s -m 600 "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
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
  grep -qi 'unknown model architecture' "$LOG" && die "this llama.cpp can't load qwen4, build the branch with ./rtx-3060/build.sh (log: $LOG)"
  grep -qiE 'out of memory|failed to allocate|resource allocation failed|cublasCreate|cudaMalloc|OutOfMemory' "$LOG" && return 1
  if [ ${#BS[@]} -gt 0 ]; then
    tail -n 5 "$LOG" >&2; BS=(); say "  llama-server stopped with -bs, trying again without it"; return 2
  fi
  tail -n 20 "$LOG" >&2
  die "llama-server stopped without a memory error, see $LOG"
}

say "engine  $SRV${VER:+ ($VER)}"
say "gpu     $GPU_NAME, $(num "$FREE") MiB free"
say "model   $MODEL"
say "mode    $([ "$STOCK" = 1 ] && echo "stock (every switch off)" || echo "patched (rtx-3060/env.sh$([ -n "$DRAFT_UB" ] && echo " deep"))")"
for step in 0 1 2 3 4 5 6 7 8; do
  say "start   window $(num "$CTX"), $KV cache, MoE cache $(num "$CACHE") MiB, MTP $([ "$MTP" = 1 ] && echo "on (n-max $NMAX)" || echo off), $THREADS threads$([ ${#EXTRA[@]} -gt 0 ] && echo ", extra: ${EXTRA[*]}")"
  try; rc=$?
  if [ "$rc" = 0 ]; then
    if [ "$STOCK" = 0 ] && [ "$MTP" = 1 ] && ! grep -q 'LLAMA_KOPT_DRAFT_RING' "$LOG"; then
      say "warning: $SRV ignored the switches, it looks like stock llama.cpp. Build the branch with ./rtx-3060/build.sh"
    fi
    say ""
    say "serving $NAME at http://$HOST:$PORT/v1 (OpenAI compatible), window $(num "$CTX")"
    say "  speed check: python3 $ROOT/probe.py $URL"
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
  [ "$step" = 8 ] && die "still out of GPU memory: free some VRAM (nvidia-smi shows what holds it) or pick a smaller preset"
  if [ "$CACHE" -gt 256 ]; then
    CACHE=$((CACHE - 512)); [ "$CACHE" -lt 256 ] && CACHE=256
    say "  out of GPU memory, stepping the MoE cache down to $(num "$CACHE") MiB"
  else
    CTX=$((CTX - 16384))
    [ "$CTX" -ge 16384 ] || die "out of GPU memory even at a tiny window: free some VRAM (nvidia-smi shows what holds it)"
    say "  out of GPU memory, stepping the window down to $(num "$CTX")"
  fi
  sleep 2
done
