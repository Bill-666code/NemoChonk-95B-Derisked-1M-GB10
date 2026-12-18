# NemoChonk 95B Derisked · 1M on GB10

**Single NVIDIA GB10 / DGX Spark** · **NVFP4 + FP8** · **MTP 1** · **1,048,576-token window**

在单台 121 GiB 统一内存的 GB10 上运行 NemoChonk Nano 95B A7B Preview Derisked。项目将 [SojuFX 的 SM121 推理方案](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark)与 [Blackfrost Research 的 Derisked 权重](https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked)组合，提供权重重建、校验、启动和测速脚本。仓库不含权重、安装包、登录凭据或私有网络配置。

[English guide](ENGLISH.md) · [中文实测数据](final-metrics.jsonl) · [四路实测](english.jsonl) · [模型许可](MODEL-LICENSE.md)

## 单机实测

| 任务 | 结果 |
| --- | ---: |
| 单路代码生成，512 token | **47.84 token/s** |
| 单路英文写作，512 token | **47.69 token/s** |
| 4 路代码生成，整批合计 | **121.04 token/s** |
| 4 路英文写作，整批合计 | **118.70 token/s** |
| 523,963 token 上下文，连续生成 512 token | **41.22 token/s** |
| 1,047,564 token 上下文，连续生成 512 token | **40.75 token/s** |

### 无缓存预填充

| 实际输入 token | 预填充 token/s | 预填充用时 | 任务 |
| ---: | ---: | ---: | --- |
| 4,132 | 2,906 | 1.42 秒 | 中文报告，两次均值 |
| 16,420 | 3,028 | 5.42 秒 | 中文报告 |
| 32,840 | 2,958 | 11.10 秒 | 中段口令命中 |
| 523,970 | 1,816 | 288.51 秒 | 中段口令命中 |
| **1,047,570** | **1,235** | **848.06 秒** | **中段口令命中** |

预填充用 vLLM 的请求计时，表中缓存命中均为零。最大样本的首 token 等待约 851 秒，准确返回了藏在合成长文中间的口令。该次只生成 6 个 token，持续生成速度另用写作任务测得。两次长文写作各复用了 523,520 个前缀 token。单路速度按首 token 到最后一个 token 计时，包含模型思考；四路吞吐使用整批总输出除以墙钟时间。测试反映这台机器及这些输入上的表现，尚未做完整质量评估。

## 快速开始

建议在独立的 Ubuntu 24.04 ARM64 环境中使用 Python 3.12、CUDA Toolkit 13.0、GCC/G++、Python 开发头文件、uv、git 和 curl。测试机使用驱动 580.173.02。建议至少预留 230 GiB 磁盘，下载、合成和依赖缓存会同时占空间。安装前检查上游代码和模型许可。在已有服务的主机上先通过其管理界面释放 GPU。

```bash
git clone https://github.com/Bill-666code/NemoChonk-95B-Derisked-1M-GB10.git
cd NemoChonk-95B-Derisked-1M-GB10
bash install.sh
.venv/bin/python assemble.py --download
.venv/bin/python assemble.py --verify-only
bash serve.sh
```

安装脚本固定 Mistral 和 SojuFX 版本，并在本机编译 FlashInfer。初次启动还会编译部分内核，可能需要数分钟。内存紧张时用 `MAX_JOBS=1 bash install.sh`。默认服务只在本机 8888 端口监听。可通过 `PORT` 和 `MODEL_DIR` 指定其他端口或权重目录。

```bash
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"NemoChonk-SojuFX-Derisked-1M","messages":[{"role":"user","content":"37 加 58 等于多少？"}],"reasoning_effort":"low","max_tokens":256}'
```

## 重建方法

1. 下载 [SojuFX NVFP4](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4/tree/5d2bd225d8166ca954b4a6f949d3394c51673505) 的四个分片、索引、模型参数和分词器。取 [Blackfrost Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked/tree/d778d18a20a1c8c082427f0445f3b0d8a32ecd5b) 的前三个分片与许可证。第四个分片不含本次需要替换的张量。
2. 按 [差异清单](nonexpert-diff.json) 写回 68 个权重张量和 27 个缩放张量，保留原有 NVFP4 路由专家和 safetensors 布局。每个输入、输出文件均有固定 SHA-256。仅在输出哈希匹配时落盘，不覆盖已有文件。
3. 已有原始分片时，按 `nvfp4.sha256` 和 `derisked.sha256` 中的文件名放入 `work/nvfp4` 与 `work/derisked`，运行 `.venv/bin/python assemble.py`。传 `--dry-run` 可以只计算输出哈希。可选的 `--delta` 只适用于持有匹配的 95 张量本地归档的环境，常规下载无需它。

## 测速

在没有其他客户端请求时执行。后两组为长时间测试，测试期间留意系统可用内存。输入、模板、思考和输出共享窗口。

```bash
bash bench-english.sh
.venv/bin/python bench.py 4096 4096 16384 32768
.venv/bin/python bench.py 1047500
.venv/bin/python bench.py --salt demo-01 523900
.venv/bin/python bench.py --salt demo-01 --write 523900 1047500
```

省略 `--salt` 时每个请求使用独立的缓存标识。需要复用前缀时才重复使用同一个标识。旧版 llama.cpp 的 [单路英文数据](english-baseline.jsonl) 留作历史对照。

## 运行限制

- 作者默认的 0.80 内存预算在这台 GB10 的长文测试中触发了系统低内存保护。这里使用 **0.64**，保留保护机制。KV 缓存约容纳 276 万 token，最多并行 4 路，四路无法同时跑满 1M。
- 支持文本、图像、工具调用，思考档位为 low、high、max。首次百万 token 请求可能超过常见客户端的默认超时。
- 脚本按实机配置整理，依赖受上游版本和网络环境影响。混合精度会改变部分数值。使用前请阅读 [上游与授权说明](NOTICE.md)。
