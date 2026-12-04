# Source

| Folder | What it holds |
|---|---|
| [`models/qwen3.8-27b/`](models/qwen3.8-27b) | Qwen3.8-27B forward pass: Gated DeltaNet, attention, MTP, images |
| [`models/inkling-2-mini/`](models/inkling-2-mini) | Inkling 2 Mini forward pass: convs, depth attention, MoE |
| [`kernels/`](kernels) | Shared GPU kernels: decode matvecs for the GGUF quant types (`mv.hip`, `mv_row.inc`, `mv_fast.inc`), MoE expert kernels (`mv_mmq.inc`), int8 prefill GEMMs (`gemm.hip`) |
| [`core/`](core) | GGUF reader, model config, lossless weight repacking, memory fit check and planner, state checkpoints, device helpers |
| [`text/`](text) | Tokenizer, chat templates and sampler (through llama.cpp's CPU code), and the CPU image encoder |

The programs that use them (server, KLD gate, command-line generation, tests) are in [`../tools/`](../tools).
Results per model, and how to reproduce them, are in [`../models/`](../models).
