# Qwen4-35B-A3B on the Strix Halo with the patched llama.cpp
# (https://github.com/sudoingX/llama.cpp, branch qwen4-strix-halo). From the qwen4-35b-mtp folder:
#   source strix-halo/env.sh
#   LLAMA_SERVER=llama.cpp-strix/build/bin/llama-server ./serve.sh --model qwen4/Q8_0 --n-max 3 -- -b 4096 -ub 4096
# Stock llama.cpp ignores all of these except GGML_VK_MAX_NODES_PER_SUBMIT. What each group does: strix-halo/README.md

if [ ! -f strix-halo/draft_vocab.txt ]; then
  echo "env.sh: source it from the qwen4-35b-mtp folder, strix-halo/draft_vocab.txt isn't here" >&2
  return 1 2>/dev/null || exit 1
fi

# MTP draft side: the head scores the 32,768 most frequent tokens at q4_0, the draft layer runs at q4_0 and attends
# its newest 32K cells, and the full Q8_0 model still verifies every draft
export LLAMA_DRAFT_VOCAB="$PWD/strix-halo/draft_vocab.txt" LLAMA_DRAFT_VOCAB_N=32768
export LLAMA_DRAFT_HEAD_TYPE=q4_0 LLAMA_DRAFT_LAYER_TYPE=q4_0 LLAMA_DRAFT_ATTN_WINDOW=32768
export LLAMA_MTP_TWO_SCHED=1 LLAMA_MTP_EH_SPLIT=1 LLAMA_SPEC_PROMPT_SKIP=1

# matvecs for the verify batches: each routed expert read once, more rows per workgroup, hyper-connection fusion
export GGML_VK_MMVID_DEDUP=1 GGML_VK_DEDUP_MAX_COLS=5 GGML_VK_RM_STDQ_N=2 GGML_VK_RM_STDQ_DEDUP=2
export GGML_VK_RM_STDQ_DEDUP_SMALLK=8 GGML_VK_HC_FUSE=3 GGML_VK_HC_DOWN_RM=1

# submit work to the GPU every 30 graph nodes instead of 100 (a stock llama.cpp switch)
export GGML_VK_MAX_NODES_PER_SUBMIT=30

# Qwen4's sparse attention: decode indexer kernel, sparse cell list, exact radix and chunked top-k,
# head-packed flash attention in prefill
export GGML_VK_LI_DEC=1 GGML_VK_LI_BT=64 GGML_VK_LI_RBP=1 GGML_VK_QSA_LIST=1 GGML_VK_FA_FLIP_HEADPACK=1
export GGML_VK_TOPK_RADIX_ROWS=64 GGML_VK_TOPK_CHUNKED=8192 GGML_VK_GRAPH_OPT_WINDOW=64

# three exact fusions in the GDN layers
export GGML_VK_FUSE_RMS_SCALE=1 GGML_VK_FUSE_RMS_MUL_MUL=1 LLAMA_GDN_CONV_STRIDED=1

# 4,096-token batches (-b 4096 -ub 4096) that give the same text as 512-token ones, with the mask kept under 4 GB
export LLAMA_UBATCH_ALIGN=512 GGML_VK_SPLITK_REF_N=512 GGML_VK_GDN_CM_MIN=1000000 LLAMA_UBATCH_MASK_CAP=1
