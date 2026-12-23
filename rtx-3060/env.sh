# Qwen4-35B-A3B on a 12 GB RTX 3060 with the patched llama.cpp (https://github.com/sudoingX/llama.cpp, branch
# qwen4-rtx3060). rtx-3060/serve.sh sources this for you. To run llama-server by hand, from the qwen4-35b-mtp folder:
#   source rtx-3060/env.sh          the short-chat set, every kernel switch (the kernels give bitwise the stock results)
#   source rtx-3060/env.sh deep     plus the long-context switches, for windows past 32K
# Stock llama.cpp ignores all of these, and the branch runs like stock without them. More in rtx-3060/README.md

_q4_dir=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
if [ ! -f "$_q4_dir/draft_vocab.txt" ]; then
  echo "env.sh: $_q4_dir/draft_vocab.txt isn't there, source env.sh from the qwen4-35b-mtp checkout" >&2
  unset _q4_dir
  return 1 2>/dev/null || exit 1
fi

# MTP draft side: the head scores the 32,768 most frequent tokens, the draft layer's weights move to the GPU, it attends
# its newest 32K cells kept in a ring, it gets its own scheduler, and the full model still verifies every draft
export LLAMA_DRAFT_VOCAB="$_q4_dir/draft_vocab.txt" LLAMA_DRAFT_VOCAB_N=32768
export LLAMA_DRAFT_LAYER_GPU=1 LLAMA_DRAFT_ATTN_WINDOW=32768 LLAMA_KOPT_DRAFT_RING=1
export LLAMA_MTP_TWO_SCHED=1 LLAMA_SPEC_PROMPT_SKIP=1

# the experts that don't fit on the card: the shared expert runs while the MoE cache copies the missed experts in, and
# the expert matvecs take a swapped grid, 4 rows per warp at the verify width and whole rows per warp for one token
export GGML_CUDA_KOPT_MISS_LATE=1 GGML_CUDA_KOPT_MOE_SWAP=1 GGML_CUDA_KOPT_MOE_RPB4=3 GGML_CUDA_KOPT_MMVQ1=1

# the dense matmuls at the verify width: few-row MMQ with one unit per ring stage, a register cap, 8 rows per warp
export GGML_CUDA_KOPT_R2MM_FEW1=1 GGML_CUDA_KOPT_R2MM_LB=1 GGML_CUDA_KOPT_R2MM_RPB8=1

# fusions in the decode graph: the hyper-connection mix, the gated norm, the shared expert's gate and SwiGLU, small-K
# matmuls with every lane busy, and a register cap on the fused GDN kernel
export GGML_CUDA_KOPT_HCPRE=1 GGML_CUDA_KOPT_HCSILU=1 GGML_CUDA_KOPT_HCUP=1 GGML_CUDA_KOPT_GNORM=1
export GGML_CUDA_KOPT_SHGATE=1 GGML_CUDA_KOPT_SHGLU=1 GGML_CUDA_KOPT_SMALLK=3 GGML_CUDA_KOPT_GDN_LB=5

# Qwen4's sparse attention: a decode indexer kernel that reads the pooled keys in place from the quantized cache, new
# top-k kernels, one pick list per row, and quantized K/V converted inside flash attention instead of a whole f16 copy
export GGML_CUDA_KOPT_LI_DEC=1 GGML_CUDA_KOPT_LI_DEC_Q=1 LLAMA_KPOOL_STRIDED=1 GGML_CUDA_KOPT_FA_ROWS_DEQ=1
export GGML_CUDA_KOPT_TOPK=1 GGML_CUDA_KOPT_TOPKV=1 GGML_CUDA_KOPT_TOPK_CHUNK_MIB=16 GGML_CUDA_KOPT_ROWS=1

# graph launch: one cached CUDA graph per graph shape, captured again after 2 steady replays, the host input copies
# waited on after the graph is queued, and a generation loop that doesn't yield its thread
export GGML_CUDA_KOPT_GRAPH_KEY=1 GGML_CUDA_KOPT_WARM1=2 GGML_SCHED_KOPT_LATE_SYNC=1 LLAMA_KOPT_NOYIELD=1

if [ "${1:-}" = deep ]; then
  # past 32K: each token's sparse attention gets its visible range instead of a full mask, a prompt ubatch runs it in
  # chunks of 256 tokens, and the draft reads the prompt in small ubatches. This set is not text-exact against stock.
  export LLAMA_KOPT_QSA_LIMIT=1 LLAMA_KOPT_QSA_CHUNK=256 LLAMA_KOPT_DRAFT_UB=${QWEN4_DRAFT_UB:-512}
else
  unset LLAMA_KOPT_QSA_LIMIT LLAMA_KOPT_QSA_CHUNK LLAMA_KOPT_DRAFT_UB
fi
unset _q4_dir
