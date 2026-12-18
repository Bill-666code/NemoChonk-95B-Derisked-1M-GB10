# Sources and attribution

This independent deployment recipe contains no model weights. The installation scripts fetch the upstream projects and apply their patches locally.

- [Mistral AI and NVIDIA · NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). Review the [Mistral 5 Ecosystem Open-Weight License](MODEL-LICENSE.md), including its commercial conditions.
- [Blackfrost Research · Derisked checkpoint](https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked) supplies 68 weights and 27 scale tensors.
- [SojuFX · NVFP4 repack](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4) supplies the base layout and routed experts.
- [SojuFX · GB10 recipe, Apache-2.0](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark/tree/354e904aefd3199fabe2256cf8b43ddded04148d) provides the SM121 diff, FlashInfer patch, projection calibration and English benchmark. Copyright 2026 sojufx. Our scripts change installation to a native virtual environment, relocate calibration data, adjust the model ID and memory settings, and handle an additional streaming field in the local benchmark.
- [Mistral vLLM fork, Apache-2.0](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3) builds on [vLLM](https://github.com/vllm-project/vllm). [FlashInfer](https://github.com/flashinfer-ai/flashinfer) is also licensed under Apache-2.0.

[Upstream Apache license text](APACHE-2.0.txt). This repository is not an official release by any of those projects.
