"""``moe-sweep``: a llama.cpp MoE offload / context-frontier harness.

Sibling to the Ollama ``ctx-sweep`` tool. Where ``ctx-sweep`` finds the largest context that fits
*entirely* in VRAM, ``moe-sweep`` maps a two-dimensional frontier for Mixture-of-Experts GGUF
models: for each context size, the *minimum* expert-offload level (``--n-cpu-moe``) that still loads
and runs stably on llama.cpp, plus the resulting throughput and VRAM/RAM footprint.

See ``SPEC-llamacpp-moe-sweep.md`` for the full specification.
"""
