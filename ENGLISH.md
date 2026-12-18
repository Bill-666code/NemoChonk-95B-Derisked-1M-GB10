# Running NemoChonk 95B Derisked on one GB10

This project reconstructs a Derisked checkpoint using the SojuFX NVFP4 routed experts and 95 replacement tensors from Blackfrost Research. It runs the SM121-patched Mistral vLLM fork with a mixed NVFP4/FP8 trunk, an FP8 output head and one MTP draft token. [See the data and methodology](README.md).

## Requirements and setup

Use a clean ARM64 Ubuntu environment with Python 3.12 and development headers, a working NVIDIA driver, CUDA Toolkit 13.0, a C++ toolchain, uv, git and curl. Allow about 230 GiB of disk headroom for source shards, reconstructed weights and build caches. Review [third-party terms](NOTICE.md) before downloading. Stop other GPU workloads first.

```bash
bash install.sh
.venv/bin/python assemble.py --download
.venv/bin/python assemble.py --verify-only
bash serve.sh
```

The OpenAI-compatible endpoint listens on loopback at port 8888. Model ID is `NemoChonk-SojuFX-Derisked-1M`. Set `PORT` or `MODEL_DIR` in both shells to override. In another terminal, wait for `curl -fsS http://127.0.0.1:8888/health`, then run:

```bash
bash bench-english.sh
.venv/bin/python bench.py 4096 16384 32768
.venv/bin/python bench.py 1047500
```

Run benchmarks on an idle endpoint. The last command sends a synthetic prompt near capacity. Our 1,047,570-token input had zero cache hits, took 848 seconds of prefill and returned the exact marker placed halfway through the text. A separate 512-token writing run decoded at 40.75 tokens/s near the context limit, reusing part of the prefix. Short code generation reached 47.84 tokens/s for one user and 121.04 tokens/s aggregate for four users.

The upstream 0.80 memory setting triggered earlyoom on this machine. At 0.64, approximately 2.76 million cached tokens fit across up to four requests. Four simultaneous full-window requests exceed that capacity. Keep the system memory guard enabled. Do not expose the unauthenticated loopback endpoint directly to the internet.
