# Models

One folder per supported model: results on an MI50 32 GB against llama.cpp, the KLD quality gate, and the scripts
to reproduce both.

| Model | Decode, Ruby vs llama.cpp | Folder |
|---|--:|---|
| Qwen3.8-27B (UD-IQ3_XXS) | 38.9 vs 30.3 tok/s (1.28×); 57.6 with MTP (1.90×) | [qwen3.8-27b](qwen3.8-27b) |
| Inkling 2 Mini (UD-Q4_K_XL) | 84.1 vs 28.1 tok/s (2.99×) | [inkling-2-mini](inkling-2-mini) |

[`kld.sh`](kld.sh) is the quality gate for any file; each folder's `bench.sh` runs its speed comparison. Every run
over time is in [bench/](../bench/README.md). Model files are not in this repository: each folder links to where
its file is published.
