# Agent-Venus-125BA6B · HyperFlare on dual RTX 4090 48 GB

面向两张 **SM89 48 GB** 显卡的独立社区移植。默认配方 `all68` 从 [inclusionAI 原始 BF16 权重](https://huggingface.co/inclusionAI/Agent-Venus-125BA6B/tree/9a2d2b8b7ced6bb795341d32ec644393eb913ff1) 构建 TP2 核心，包含预填充、单路、四路及六路和八路优化。无需先构建旧版核心。

| 生产设置 | 值 |
| --- | --- |
| 文本并发 / 图像并发 | 8 / 1，单图已测 |
| 输入与输出合计上限 | 单请求 262,144 token，参考机实测共享 KV 池 1,015,808 token |
| 预填充 / 投机 | chunk 4096，固定两枚 MTP 草稿，验证宽度 3 |
| 精度 | 路由专家 MXFP4，PLE 表 FP8，主注意力投影、共享专家、视觉和主输出头保留 BF16 |
| 主机与调度 | PLE 常驻 RAM，前缀缓存 64G，吞吐优先 |
| API | `http://127.0.0.1:8076/v1` · `Agent-Venus-125BA6B` |

八路共享显存池。八条各 262K 的请求无法同时驻留。标准 24 GB 4090 不满足这份配方的显存要求。

## 从零部署

先读 [硬件、依赖、空间、签名与故障恢复](docs/DEPLOY.md)。准备 Linux、可用的双向 GPU P2P、CUDA Toolkit、Rust、uv、protoc、zstd 和两张空闲卡。下例用同一账号执行。建议至少 192 GiB 主存，源码、原权重与工作区放在有约 1 TiB 可用空间的文件系统上。实际预算见部署说明。

```bash
git clone https://github.com/bluewowo/flare-agent-venus-sm89.git
cd flare-agent-venus-sm89
export VENUS_WORK="$HOME/venus-all68"
export CUDA_VISIBLE_DEVICES=0,1
./venus.sh all
./venus.sh serve
```

第二个终端进入仓库，沿用相同的 `VENUS_WORK` 和 `PORT`。先做自检和缓存预热，独占窗口再做压测。

```bash
export VENUS_WORK="$HOME/venus-all68"
curl -fsS http://127.0.0.1:8076/v1/models
./venus.sh test
./venus.sh bench
```

## 六路与八路实测

单批所有输出 token 除以从并发发起到最后一路结束的墙钟时间，**包含首字**。对照组 dual8 已包含单路和四路优化。每个组合一次，未命中前缀缓存。小幅差异可能受波动影响。

| 工作负载 | dual8 总 tok/s | all68 总 tok/s | 变化 |
| --- | ---: | ---: | ---: |
| 六路数字序列 | 867.5 | 889.2 | +2.5% |
| 八路数字序列 | 975.0 | 1,029.7 | +5.6% |
| 六路代码 | 735.7 | 750.3 | +2.0% |
| 八路代码 | 887.0 | 915.8 | +3.2% |

早期四路分阶段对照中，8K 冷预填充从 8,101 提高到 11,130 tok/s。八路最终版另测约 65K 同材料换题，命中 65,024 token，首字从 5.567 秒降到 0.264 秒。详见 [调优过程、失败方案和验收边界](docs/TUNING.md)。

## 仓库内容

- [venus.sh](venus.sh) 管理隔离工作区、构建、转换、导出、优化、启动和验收。
- [sources.lock](sources.lock) 与 [patches](patches) 固定四套公开源码、完整差异及目标 Git tree。
- [src](src) 对齐权重、前端和量化格式。[kernels](kernels) 与 [tools](tools) 生成本地算子、重写计算图、重新签名并验证。[tests](tests) 提供接口与并发检查。
- 本仓库只分发代码和配方。原权重按模型作者的许可使用。补丁涉及的依赖保留各自许可和声明，见 [NOTICE](NOTICE) 与 [LICENSE](LICENSE)。每台部署机本地生成开发签名，仓库不提供私钥、编译产物或已签名核心。
