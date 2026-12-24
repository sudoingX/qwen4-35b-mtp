#!/usr/bin/env bash
# download.sh: get Qwen4-35B-A3B for serve.sh, the official model or an uncensored one (32 GB each).
#
#   ./rtx-3060/download.sh                 the official model, unsloth's UD-IQ4_XS, into ./qwen4
#   ./rtx-3060/download.sh --uncensored    OS-Software's uncensored v3 in the same quant, into ./qwen4-uncensored
#
# Options: --dir PATH (where the two folders go, default this repo), --no-check (skip the sha256 check at the end)
# Both use the same 11.5 GB n-gram table, so the second model you get is a 20.5 GB download. A file that's already there
# stays, and a stopped download picks up where it was. Both are pinned to the version the README's numbers come from.
set -u -o pipefail

die() { printf 'download.sh: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }
gb() { awk -v b="$1" 'BEGIN {printf "%.1f GB", b / 1e9}'; }
size() { stat -Lc %s "$1" 2>/dev/null || echo 0; }

HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$(cd "$HERE/.." && pwd)
HF=${HF_ENDPOINT:-https://huggingface.co}
KIND=official CHECK=1

while [ $# -gt 0 ]; do
  case $1 in
    --uncensored) KIND=uncensored ;;
    --dir) DIR=${2:?--dir needs a path}; shift ;;
    --no-check) CHECK=0 ;;
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1 (see ./rtx-3060/download.sh --help)" ;;
  esac
  shift
done
command -v curl >/dev/null || die "needs curl"
[ "$CHECK" = 0 ] || command -v sha256sum >/dev/null || die "needs sha256sum (or skip the check with --no-check)"

# the pinned files: shard 1 is the model, shard 2 the n-gram table, byte for byte the same in both repos
MODEL_SIZE=20516282464
TABLE_SIZE=11520258240
TABLE_SHA=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
O_DIR=$DIR/qwen4/UD-IQ4_XS
O_NAME=Qwen4-35B-A3B-UD-IQ4_XS
U_DIR=$DIR/qwen4-uncensored
U_NAME=Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS
if [ "$KIND" = official ]; then
  URL=$HF/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS
  OUT=$O_DIR NAME=$O_NAME FLAG='' OTHER=$U_DIR/$U_NAME-00002-of-00002.gguf
  FROM=unsloth/Qwen4-35B-A3B-GGUF WHY=" (unsloth put Qwen's new MTP head in on Dec 7)"
  MODEL_SHA=9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832
else
  URL=$HF/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF/resolve/a31d2884817f3a887bf3df014d9ac4106a287b18
  OUT=$U_DIR NAME=$U_NAME FLAG=' --uncensored' OTHER=$O_DIR/$O_NAME-00002-of-00002.gguf
  FROM=OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF WHY=''
  MODEL_SHA=40c7bdd2fd62becb73f69e1a2b921892047deff976376091ceba6419f8064e01
fi
MODEL=$OUT/$NAME-00001-of-00002.gguf
TABLE=$OUT/$NAME-00002-of-00002.gguf
mkdir -p "$OUT" || die "can't write to $OUT"

# the table: share the other model's copy when it's on this disk
if [ ! -e "$TABLE" ] && [ "$(size "$OTHER")" = "$TABLE_SIZE" ]; then
  if ln -L "$OTHER" "$TABLE" 2>/dev/null || ln -s "$(realpath "$OTHER")" "$TABLE"; then
    say "table   shared with $OTHER, nothing to download"
    rm -f "$TABLE.part"
  fi
fi

# room for what's still missing
NEED=0
for f in "$MODEL $MODEL_SIZE" "$TABLE $TABLE_SIZE"; do
  p=${f% *} s=${f##* }
  [ -e "$p" ] || NEED=$((NEED + s - $(size "$p.part")))
done
FREE=$(($(df -Pk "$OUT" | awk 'NR == 2 {print $4}') * 1024))
[ "$NEED" -eq 0 ] || [ "$FREE" -gt $((NEED + 1000000000)) ] || \
  die "$(gb "$NEED") to download and only $(gb "$FREE") free at $OUT (another disk works too: --dir PATH, then serve.sh --model)"

get() { # LABEL FILE SIZE
  local n
  if [ -e "$2" ]; then
    n=$(size "$2")
    [ "$n" = "$3" ] || die "$2 is $n bytes and should be $3: move it away and run this again"
    say "$1   already here: $2"
    return 0
  fi
  say "$1   $(gb "$3") from $FROM into $OUT"
  local try=1
  while [ "$(size "$2.part")" != "$3" ]; do   # each try resumes, and a connection that stalls for a minute counts as dropped
    curl -fL -C - --connect-timeout 20 --speed-limit 10000 --speed-time 60 --progress-bar -o "$2.part" "$URL/${2##*/}" && break
    [ "$try" -lt 5 ] || die "the download keeps stopping, run the same command again and it picks up from there"
    try=$((try + 1))
    say "        connection dropped, picking it up again (try $try of 5)"
    sleep 3
  done
  n=$(size "$2.part")
  [ "$n" = "$3" ] || die "$2.part is $n bytes and should be $3: delete it and run this again"
}
get "model" "$MODEL" "$MODEL_SIZE"
get "table" "$TABLE" "$TABLE_SIZE"

# check: a fresh download only gets its real name once its sha256 matches
for f in "$MODEL $MODEL_SHA" "$TABLE $TABLE_SHA"; do
  p=${f% *} sha=${f##* } src=''
  if [ -e "$p" ]; then src=$p; else src=$p.part; fi
  if [ "$CHECK" = 1 ]; then
    say "sha256  ${p##*/}"
    if [ "$(sha256sum "$src" | cut -d' ' -f1)" != "$sha" ]; then
      [ "$src" = "$p" ] && die "$p isn't the version this repo was tested with$WHY: move it away and run this again, or keep it and serve it as it is"
      rm -f "$src"
      die "${p##*/} came down damaged, so I removed it: run this again"
    fi
  fi
  [ "$src" = "$p" ] || mv "$src" "$p" || die "can't write $p"
done
say ""
if [ "$DIR" = "$(cd "$HERE/.." && pwd)" ]; then
  say "ready   ./rtx-3060/serve.sh$FLAG"
else
  say "ready   ./rtx-3060/serve.sh$FLAG --model $OUT"
fi
