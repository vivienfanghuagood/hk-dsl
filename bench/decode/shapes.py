"""The decode-phase shapes this bench measures, and how many bytes each kernel
must read.

Drawn from Qwen/Qwen3.8-27B's text_config (hf, snapshot 2026-12): hidden 5120,
intermediate 17408, 64 layers of which every 4th is full attention (16 layers),
24 query heads x head_dim 256, 4 kv heads (a GQA group of 6), vocab 248320, and
vLLM's page of 16 tokens.  Batch 1: the regime where decode attention and the
decode GEMVs are pure DRAM problems and the only parallelism attention has is
kv_heads x splits.

Not covered here: batch > 2 (a different plan), head_dim 128 (bench.tune and
paged_decode.plan already treat it), models whose kv_heads make pairs > 4, and
the 248320x5120 lm_head on a card with less than ~3 GB free (the run reports it
as a skip with the byte counts).
"""

HEADS, KV_HEADS, D, GROUP, PAGE = 24, 4, 256, 6, 16
FULL_ATTN_LAYERS = 16

#: decode attention: (context length)
CONTEXTS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]

ATTENTION = [{"ctx": c, "heads": HEADS, "kv_heads": KV_HEADS, "d": D, "group": GROUP,
              "page": PAGE, "reqs": 1,
              "source": ["Qwen/Qwen3.8-27B full_attention_layer text_config"]} for c in CONTEXTS]

#: the model's decode GEMVs: (N, K) with M = 1, and how many times a step calls it
GEMV = [
    {"n": 16384, "k": 5120, "calls": 48, "source": ["Qwen/Qwen3.8-27B gdn_in_proj"]},
    {"n": 5120, "k": 6144, "calls": 48, "source": ["Qwen/Qwen3.8-27B gdn_out_proj"]},
    {"n": 12288, "k": 5120, "calls": 16, "source": ["Qwen/Qwen3.8-27B attn_q_gate"]},
    {"n": 2048, "k": 5120, "calls": 16, "source": ["Qwen/Qwen3.8-27B attn_kv"]},
    {"n": 5120, "k": 6144, "calls": 16, "source": ["Qwen/Qwen3.8-27B attn_o_proj"]},
    {"n": 34816, "k": 5120, "calls": 64, "source": ["Qwen/Qwen3.8-27B mlp_gate_up"]},
    {"n": 5120, "k": 17408, "calls": 64, "source": ["Qwen/Qwen3.8-27B mlp_down"]},
    {"n": 248320, "k": 5120, "calls": 1, "source": ["Qwen/Qwen3.8-27B lm_head"]},
]


def KV_BYTES(ctx, d=D, kv_heads=KV_HEADS):
    """K and V of one sequence, bf16: the bytes a decode-attention call must read."""
    return 2 * ctx * d * kv_heads * 2
