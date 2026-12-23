#!/usr/bin/env bash
# build.sh: get and build the patched llama.cpp for the RTX 3060 (CUDA, any RTX 30 card).
#
#   ./rtx-3060/build.sh                    clone the qwen4-rtx3060 branch into ./llama.cpp-3060 and build llama-server
#   ./rtx-3060/build.sh --dir PATH         clone and build somewhere else (an existing clone gets fetched and updated)
#   ./rtx-3060/build.sh --arch native      CUDA arch: 86 (the default, every RTX 30 card), native, or a list like "86;89"
#   ./rtx-3060/build.sh --jobs N           parallel compile jobs (default: the number of CPUs)
#
# Options: --repo URL (default https://github.com/sudoingX/llama.cpp), --ref BRANCH|COMMIT (default the tested commit)
# Needs git, cmake 3.18 or newer, a C++17 compiler and the CUDA toolkit 12.4 or newer (nvcc). It prints the path of
# llama-server at the end, and rtx-3060/serve.sh finds it there on its own.
set -u -o pipefail

die() { printf 'build.sh: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
REPO=https://github.com/sudoingX/llama.cpp
BRANCH=qwen4-rtx3060
TESTED=8326b562193de2755c46e908ac4809fec089aa58
REF=''
DIR=$ROOT/llama.cpp-3060
ARCH=86
JOBS=$(nproc 2>/dev/null || echo 4)

while [ $# -gt 0 ]; do
  case $1 in
    --dir) DIR=${2:?--dir needs a path}; shift ;;
    --arch) ARCH=${2:?--arch needs 86, native or a list}; shift ;;
    --jobs) JOBS=${2:?--jobs needs a number}; shift ;;
    --repo) REPO=${2:?--repo needs a URL or path}; shift ;;
    --ref) REF=${2:?--ref needs a branch or commit}; shift ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1 (see ./rtx-3060/build.sh --help)" ;;
  esac
  shift
done
case $JOBS in ''|*[!0-9]*) die "--jobs takes a whole number" ;; esac

command -v git >/dev/null || die "needs git"
command -v cmake >/dev/null || die "needs cmake 3.18 or newer (pip install cmake works)"
if ! command -v nvcc >/dev/null; then
  for d in /usr/local/cuda/bin /usr/local/cuda-*/bin /opt/cuda/bin; do
    [ -x "$d/nvcc" ] && { PATH=$d:$PATH; break; }
  done
fi
command -v nvcc >/dev/null || die "no nvcc: install the CUDA toolkit 12.4 or newer, or put its bin folder on PATH"
NVCC=$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')
case $NVCC in
  ''|[0-9].*|1[01].*|12.[0-3]) die "nvcc ${NVCC:-?} is too old, the branch needs CUDA 12.4 or newer" ;;
esac
if [ "$ARCH" = native ] && ! nvidia-smi >/dev/null 2>&1; then
  die "--arch native needs a working GPU driver (nvidia-smi failed), use --arch 86"
fi

# the source: a fresh clone, or an existing clone brought to the ref (a commit, or the head of a branch)
WANT=${REF:-$TESTED}
case $WANT in @*) WANT=$BRANCH ;; esac
IS_SHA=0
case $WANT in *[!0-9a-f]*) ;; *) [ ${#WANT} -ge 7 ] && IS_SHA=1 ;; esac
FETCH=$BRANCH
[ "$IS_SHA" = 0 ] && FETCH=$WANT
if [ -d "$DIR/.git" ]; then
  [ -n "$(git -C "$DIR" status --porcelain --untracked-files=no)" ] && die "$DIR has local changes, commit or stash them first"
  say "fetch   $REPO ($FETCH) into $DIR"
  git -C "$DIR" fetch -q "$REPO" "$FETCH" || die "git fetch failed"
else
  [ -e "$DIR" ] && die "$DIR exists and isn't a git clone, pick another --dir"
  say "clone   $REPO ($FETCH) into $DIR"
  git clone -q --filter=blob:none --branch "$FETCH" "$REPO" "$DIR" || die "git clone failed"
  git -C "$DIR" fetch -q "$REPO" "$FETCH" || die "git fetch failed"
fi
if [ "$IS_SHA" = 1 ]; then
  git -C "$DIR" cat-file -e "$WANT^{commit}" 2>/dev/null || die "commit $WANT isn't on $FETCH in $REPO"
  git -C "$DIR" checkout -q --detach "$WANT" || die "git checkout $WANT failed"
else
  git -C "$DIR" checkout -q --detach FETCH_HEAD || die "git checkout $FETCH failed"
fi
say "source  $(git -C "$DIR" log -1 --format='%h %cd %s' --date=short)"
[ "$(git -C "$DIR" rev-parse HEAD)" = "$TESTED" ] || say "        (not the tested commit $TESTED)"

# the build: CUDA, static, llama-server only
say "build   CUDA arch $ARCH, nvcc $NVCC, $JOBS jobs (10 to 40 minutes on a desktop CPU)"
LOG=$DIR/build-3060.log
{ cmake -S "$DIR" -B "$DIR/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  && cmake --build "$DIR/build" --config Release -j "$JOBS" --target llama-server; } >"$LOG" 2>&1 \
  || { tail -n 30 "$LOG" >&2; die "the build failed, the whole log is $LOG"; }
SRV=$DIR/build/bin/llama-server
[ -x "$SRV" ] || die "no llama-server after the build, see $LOG"
"$SRV" --help 2>&1 | grep -q 'draft-mtp' || die "$SRV has no draft-mtp, this isn't the right tree"
say ""
say "built   $SRV"
say "next    hf download unsloth/Qwen4-35B-A3B-GGUF --include \"UD-IQ4_XS/*\" --local-dir qwen4"
say "        ./rtx-3060/serve.sh"
