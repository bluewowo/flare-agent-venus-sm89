# 从原始权重部署 TP2 MXFP4 八并发

[返回首页](../README.md) · [原理、数据与验收](TUNING.md)

## 1. 环境与容量

参考环境为 Linux x86_64，2 × RTX 4090 48 GB，SM89，驱动 595.71.05，系统 nvcc 13.0.88，Python 3.12，PyTorch 2.14.1+cu132，Triton 3.8.0。系统编译器与 PyTorch 分发的运行库版本可不同。准备 git、curl、uv、Rust stable 与 Cargo、g++、OpenMP、CMake、Ninja、pkg-config、OpenSSL 开发文件、protoc、libzstd、flock 及 CUDA Toolkit。确保 nvcc、ptxas 可执行。按环境设 `CUDA_HOME`，默认 `/usr/local/cuda`。使用有权访问 GPU 和提高自身资源限额的普通用户。

```bash
nvidia-smi
nvidia-smi topo -m
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
nvcc --version
protoc --version
rustc --version
uv --version
ulimit -Hn
ulimit -l
free -h
df -h "$HOME"
```

必须确认双向读写可用。导出和验收时两卡独占，显存需接近全空。文件描述符硬上限至少 65,536。参考环境为锁页预留约 250 GiB 的上限，实际占用随运行变化。检查容器、systemd 和宿主机各自的限制。脚本不安装驱动，不改变系统服务、功耗、时钟或其他模型。

- BF16 源分片合计 360,000,187,216 字节。可单独放在 NAS。检查点数据区 127,684,427,770 字节。另给 PLE 原始暂存、核心、编译缓存、虚拟环境和临时文件留足空间。首次导出前建议再留至少 160 GB。工作区使用支持硬链接的 Linux 本地文件系统。
- 主机 PLE 约 47.7 GiB，前缀缓存预算 64G，另计模型进程、输入暂存及系统余量。192 GiB 是规划建议，非测试出的最低配置。不要把前缀预算直接加到单请求长度。
- 安装阶段需要访问 GitHub、Rust 依赖、PyPI、PyTorch 和模型仓库。公开仓库不要求部署者提供发布者的 GitHub 令牌或签名私钥。

## 2. 一次构建或逐段执行

在仓库根目录执行。新工作区只对应一个版本和一个账号，路径保持固定。`all` 依次执行 build、download、convert、export、optimize，成功后单独 `serve`。已有同一版本完整原权重时，使用下面的分步方式，跳过 download。不要同时执行两套命令。

```bash
export VENUS_WORK="$HOME/venus-all68"
export CUDA_VISIBLE_DEVICES=0,1
export VENUS_SOURCE="$VENUS_WORK/source"
./venus.sh build
./venus.sh devices
./venus.sh download
./venus.sh convert
./venus.sh export
./venus.sh optimize
./venus.sh serve
```

1. `prepare` 单独拉取四个公开提交、应用补丁并核对目标 Git tree。`build` 自动包含此步，再准备 FlashInfer 子模块、独立 Python 环境与 Rust CLI。配方、Ignition、FlashInfer、运行引擎各自锁定。`uv --no-sources` 阻止依赖解析器拉取未打补丁的 main。只从 PyTorch 两个包的链接索引取 CUDA 轮子，普通构建依赖从 Python 包索引解析。确认输出的模块路径位于本工作区。构建引擎用 runtime 树，Python 导出与 proto 用 inference 树。
2. `download` 固定模型修订 `9a2d2b8b7ced6bb795341d32ec644393eb913ff1`。`convert` 在 CPU 检查前端和索引摘要、163 个分片字节数与 1,658 个源条目，未逐片重算完整权重哈希。输出应有 `PASS 24 cases`、`indexed 152089 127684427770` 和 `validated 152089`。中断后仅可在同版本、同来源、同算法的工作区重跑 convert，避免混用旧分片。
3. `export` 将完整的 ckpt 作为输入。首次导出无需借用其他核心，不使用旧权重复用选项。物理卡由 CUDA_VISIBLE_DEVICES 选择，进程内编号始终是 0、1。参数为文本并发 8、图像并发 1、chunk 4096、两枚草稿、4 个编译 worker、关闭自动调参。只接受唯一一套新原始核心，记录在 `tune/raw.path`。
4. `optimize` 编译窄宽两组门控，逐位对照，检查宽图 4 个尺寸模块一致性。依据本次图资源生成 CUDA 表，重新打包与签名，检查双 rank 结构、布局与数值。`tune/all68.path` 为候选，全部通过才写 `tune/qualified.path` 和 `tune/verified.sha256`。`verify` 可在空卡上重新验收已生成的候选。不要把手改指针当成验收。
5. `serve` 在前台运行，校验已验收的入口与运行引擎，默认只绑定回环。用 Ctrl+C 正常停止并等进程释放两卡。需要对外提供服务时，由部署者单独配置带访问控制的代理。脚本不带自动切卡或开机服务。

## 3. 签名、验证与备份

首次导出在 `$VENUS_WORK/config` 建立本机开发身份。`development-signing-key.pem` 只供本地签名，`development-publisher.json` 保存公开身份，`trust.toml` 保存本地信任选择。重打包前核对私钥对应的公钥摘要与原始核心签名者。启动前 `identity.py` 检查发布者、核心、部署以及两个 rank 的签名。CLI 只对这个工作区内自己生成并验证的开发身份传递信任参数。`--bypass-performance-check` 跳过性能检查，签名验证仍启用。

仅使用自己控制的空工作区，禁止用陌生人提供的 config 或核心覆盖它。私钥应离线加密备份，限制文件访问。密钥丢失时已有核心仍可由原公钥验证，重新派生请新建目录从检查点重导。跨机迁移保留完整核心目录、原始与衍生核心、运行引擎、公开身份、配置、版本和验收记录，注意绝对路径及硬链接。重新导出的身份和核心摘要会改变。个人令牌、SSH 密钥、其他机器的 PEM 都不参与首次构建。

## 4. 接口、预热和验收

第二个终端同样设置 VENUS_WORK。可以用 `PORT` 改端口，两个终端需一致。

```bash
export VENUS_WORK="$HOME/venus-all68"
curl -fsS http://127.0.0.1:8076/v1/models
./venus.sh warm
curl -fsS http://127.0.0.1:8076/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Agent-Venus-125BA6B","messages":[{"role":"user","content":"只输出 31 加 12 的结果"}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
./venus.sh test
./venus.sh bench
curl -fsS http://127.0.0.1:8076/metrics | grep -E '^flare_(active_requests|pending_requests|requests_failed_total|cache_reused_tokens_total) '
```

每次启动后运行 warm 或 test，test 已含预热。test 还覆盖同题第二次、四路算术、工具名和参数 JSON、变批、长文和图像。bench 在无其他流量时发六路、八路数字及代码请求。查看 `peak_active`、`full_samples`、`overlap_sec`、`cached` 和 `failed`。比较冷输入前应采用相同冷启动条件并确认命中量。重复执行可能复用之前的材料。

## 5. 恢复

| 现象 | 处理 |
| --- | --- |
| Git tree 或 patch 不符 | 检查 Git URL 重写、基准提交及本地改动。新建 VENUS_WORK，保留失败目录和日志 |
| packaging.licenses 导入失败 | 确认使用本仓库安装命令。不要把整个 CUDA 软件源放在 PyPI 前面。检查私有镜像是否提供 packaging 24.2 以上 |
| GDN、griddepcontrol 或 TMA 报错 | 查看实际导入的三个模块路径及 CUDA 架构，检查四套补丁是否齐全 |
| 签名不匹配 | 检查 config 与 raw.path 是否同源，不放宽签名检查 |
| 图计数、参数、门控比较或位对照失败 | 停止推广，保留日志。若只是优化失败，空卡上用 `./venus.sh raw` 启动本次未重排的原始核心对照。该核心已含导出阶段的通信补丁 |
| KV 池小或 OOM | 检查两卡其他进程、锁页、主机可用内存、驱动和缓存规划。先降低实际同时在途的长请求数 |
| 第二次请求出错 | 保留首轮与复用轮的答案、命中量及图类型，优先检查 resume 和布局还原 |

重做全量导出使用新的工作区。不要直接删除共享 blob、改写硬链接的权重或复制其他设备的 cubin。
