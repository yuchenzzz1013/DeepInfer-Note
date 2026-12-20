# DeepInfer MoE 路径

## 符号表

| 符号 | 含义 |
|---|---|
| `T` | **本 rank** 本地 token 数（不是全局 token） |
| `H` | hidden size |
| `I` | MoE 中间维（expert intermediate size） |
| `K` | 每 token 选中的专家数（top-k） |
| `M` | dispatch 后本 rank 收到的**全局路由展开行数**，等于 `sum(psum 差分)`；`M=0` 时 `psum[-1]==0`（全零，相邻项全相等），`combine` 仍执行（shared 加项依赖它）。`ep_size=1` 时 `M` 在数值上等于 `T*K`（padding 前）；“不等于”针对多卡场景 |
| `E_logical` | 逻辑专家总数（如 384） |
| `E_physical` | 物理专家（槽位）总数 = `E_logical + n_redundant` |
| `E_local_r` | **本 rank** 实际承载的物理槽位数。来自 runtime metadata；当前恒等于 `E_local_uniform`，作为独立符号保留仅为未来扩展 |
| `E_local_uniform` | `E_physical // ep_size`。构造期硬断言 `E_physical % ep_size == 0`，当前实现是**唯一分配方式**（均匀），不均匀分配不是受支持运行时状态 |
| `w_route` | `topk_weights`，`[T,K]` FP32，gate 归一化后的路由权重，**不含** `routed_scaling_factor` |
| `w_scaled` | 概念量 `w_route * routed_scaling_factor`（`[T,K]`）。运行时不显式存在该 `[T,K]` 张量，实际以展开后的 `w_scaled_dispatch` 逐行乘入 |
| `w_dispatch` | `dispatched_topk_weights`，`[M]` FP32，dispatch 展开后的 `w_route` |
| `w_scaled_dispatch` | `w_dispatch * routed_scaling_factor`，`[M]` FP32，在 SwiGLU 后、per-token cast 前乘入（普通/Mega 一致） |
| `psum` | `psum_num_recv_tokens_per_expert`，长度 `E_local_r+1` 的前缀和 |
| `limit_num_sms` | 在 shared GEMM 执行期临时扣减 GEMM 可见 SM 数的上下文管理器，为 combine 通信内核保留 SM 预算，结束后恢复 |
| `MHC` / `HC` | Manifold-Constrained Hyper-Connection，残差流上的混合连接（本仓两种写法指同一机制） |
| `ZOS buffer` | ZeRO-Offload / 分区权重缓冲（MoE 域内指权重分区暂存区） |
| `DFlash` | DeepInfer 的算子/内核加速库（与 DeepGEMM 并列的内部组件） |
| `TMA` | Tensor Memory Accelerator，Hopper+ 的张量内存寻址单元；文中“TMA-aligned”指满足 TMA 对齐要求 |
| `EPBuffer` | EP 通信缓冲封装（all-to-all / combine 的入口） |
| `SymmBuffer` | 对称内存缓冲（EP 各 rank 地址对称），Mega 路径承载激活与路由元数据 |
| `EventOverlap` | stream/event 重叠工具（capture/wait 封装） |
| 量化格式 | MXFP4 = E2M1 4 位权重；UE8M0 = 8 位无符号指数 scale（无尾数位，仅出现在 scale 张量，不作激活/权重存储 dtype）；E4M3 = FP8 激活 |

**四权重关系速查**（展开 × scaling）

| | 不含 scaling | 乘 `routed_scaling_factor` |
|---|---|---|
| **未展开 `[T,K]`** | `w_route`（= `topk_weights`） | `w_scaled`（概念量） |
| **已展开 `[M]`** | `w_dispatch`（= `dispatched_topk_weights`） | `w_scaled_dispatch`（实际乘入量） |

## 0. 一图先建立心智

```mermaid
flowchart LR
  IN["hidden_states [T,H]"] --> G["gate_forward<br/>→ 内部调用 bf16_mega_gate<br/>sqrtsoftplus+noaux_tc<br/>逻辑→物理查表（物理槽位 id）"]
  G --> TK["topk_idx [T,K] int32（全局物理槽位）<br/>w_route [T,K] FP32（不含 scaling）"]
  TK --> D{"use_mega_moe?<br/>is_gpu or fp8xfp4<br/>且 mma in {...}<br/>且 within NVL"}
  D -- 普通路径 --> DP["dispatch（DeepEP all-to-all）<br/>permute 在 vendor 内"]
  DP --> GE["grouped GEMM gate_up → SwiGLU<br/>→ ×w_scaled_dispatch → per-token cast"]
  GE --> DN["grouped GEMM down"]
  DN --> CB["EPBuffer.combine（归约+shared 加项，一次调用）"]
  SH["shared expert（从 hidden_states 分叉，<br/>与 dispatch/combine 通信并发，不进 all-to-all）"] --> CB
  CB --> OUT["[T,H] BF16"]
  D -- "Mega 融合（routed+shared+SwiGLU+combine；gate 仍在外部）" --> E2["产出 topk_idx/w_route"]
  E2 --> MF["mega_moe_forward<br/>写/绑定 SymmBuffer 路由元数据"]
  MF --> FM["mega_moe_func"]
  FM --> OUT
  CAP["ep_buffer.capture()<br/>（事件状态，虚线=控制）"]
  DP -.-> CAP
  SH -.-> CAP
```

最容易误读的三点：
1. **MoE 不是单层线性**：它是 dispatch→grouped GEMM→combine 三段流水线；Mega 是这条链路的融合替代（gate 仍在外部）。
2. **“专家”有两层含义**：逻辑专家（训练语义，如 384）与物理槽位（部署语义，含冗余）；本仓路由产出的是**全局物理槽位 id**。`E_physical % ep_size == 0` 是构造期硬断言，当前实现只有均匀分配（`E_physical // ep_size`）一种方式，不均匀分配不是受支持的运行时状态。
3. **本仓不实现 permute/all-to-all/GEMM kernel**：那些在 DeepEP / DeepGEMM / TileKernels 内，本仓只见调用封装。

## 1. NVIDIA MoE 代码地图

| 文件 | 角色 |
|---|---|
| `v4_modules/moe.py` | `TopKGate` 定义、专家语义（逻辑/物理，文件头注释） |
| `v4_modules/mlp.py` | `DeepseekMoE` 实现：`forward`、`gate_forward`、`dispatch`、`routed_experts_forward`、`mega_moe_forward`、`combine` 调用段 |
| `parallel_utils/userbuffer.py` | `EPBuffer` / `SymmBuffer` 生命周期、capture |
| `hugging_face/weights.py` | 权重加载与 Mega 重排 |
| `eplb/` | 专家负载均衡重排、映射维护 |
| `cuda_graph_runner.py` | decode 图捕获与桶管理 |

`moe.py` 定义 `TopKGate`（权重、bias、打分与路由配置）；`gate_forward` 是运行时调度方法，内部调用 `bf16_mega_gate` 算子。

## 2. 从 `generate` 到 MoE 的完整调用链

```mermaid
flowchart TD
  A["generate / offline_inference"] --> B["DeepseekForCausalLM.forward"]
  B --> C["DeepseekModel.forward"]
  C --> LF["逐 DecoderLayer"]
  LF --> PF["pre-norm / MHC Attention + 残差"]
  LF --> PL["pre-norm / MoE（DeepseekMoE.forward）"]
  PL --> G["gate_forward → bf16_mega_gate"]
  G --> R{"use_mega_moe?"}
  R -- no --> N["普通路径：dispatch → grouped GEMM → combine"]
  R -- yes --> M["Mega 融合路径"]
  N --> O["[T,H] BF16"]
  M --> O
  O --> POST["HC post / MHC mix → 残差 add_"]
  POST --> SM["Sampler / 下一层"]
  CG{"graph replay?"}
  CG -- "yes（替代 Python forward）" --> SM
  CG -- no --> B
```

| 层 | 关键动作 |
|---|---|
| 入口 | `examples/offline_inference.py` / `entrypoints/llm.py` |
| 模型 | `DeepseekForCausalLM` → `DeepseekModel` → `DecoderLayer` |
| DecoderLayer | pre-norm → Attention（MHC/MLA）→ 残差 → pre-norm → MoE → 残差 → HC post / MHC mix |
| MoE 入口 | `DeepseekMoE.forward`：解析 `hidden_states`（BF16 或 FP8 对；gate 侧取 BF16 副本/反量化）、判 Mega、汇合输出 |

> **gate 输入 dtype**：`bf16_mega_gate` 要求输入为 BF16 张量 `[T,H]`；当 `hidden_states` 以 `(FP8, scale)` 对传入 MoE 时，`gate_forward` 在调用前取用上游保留的 BF16 副本或做一次本地反量化，**FP8 张量本身不进入 gate GEMM**。

## 3. 专家语义：逻辑 / 物理 / 本地槽位

- **逻辑专家**：训练期语义 id（0..`E_logical-1`，如 384）。
- **物理槽位**：部署期 id（0..`E_physical-1`），`E_physical = E_logical + n_redundant`。冗余专家是“同一逻辑专家的多个物理副本”，用于 EPLB 把热点逻辑专家分散到多卡。
- **本 rank 物理槽区间**：`[rank*E_local, (rank+1)*E_local)`，其中构造期硬断言 `E_physical % ep_size == 0`，当前实现按 `E_local = E_physical // ep_size` 均匀分配，这是唯一分配方式；不均匀分配不是受支持的运行时状态。`E_local_r` 从 runtime metadata 读取，当前恒等于 `E_local_uniform`；作为独立符号保留是为未来扩展，当前可直接按 `E_physical // ep_size` 计算。

副本选择：`topk_idx` 需要在“逻辑专家 → 物理槽位”之间做选择。当某逻辑专家有多个冗余物理副本时，选哪个副本由 EPLB 映射与元数据决定（具体实现见 `eplb/` 映射更新处）；副本选择不改变 `w_route` 数值，per-expert 负载统计按**逻辑专家**维度聚合。

**常见误读**

- “384 逻辑专家 + EP64 → 每卡 6 个专家”：无冗余时 `E_logical/ep_size = 6`（逻辑视角）；有冗余时物理槽/卡 = `E_physical//ep_size`（整除+均匀时），通常大于 6；当前实现只有这一种均匀分配方式，不存在“不均分配”的运行时状态。
- 逻辑→物理的映射在 EPLB 重排时会变；因为 `topk_idx` 是查表后的物理槽位，**EPLB 重排会改变 `gate_forward` 输出的 `topk_idx` 数值**，这是旧 graph 失效的根因之一。
- 冗余副本不是“另一份不同专家”，而是同一逻辑专家的可替换承载单元。

## 4. 门控（Gate）：不是 softmax top-k

`gate_forward` 流程：

```mermaid
flowchart TD
  H["hidden_states [T,H]<br/>gate 权重与 GEMM 激活恒 BF16<br/>（FP8 时取 BF16 副本 / 反量化，FP8 不进 gate GEMM）"] --> LG["gate GEMM（ReplicatedLinear, fp32 out）"]
  LG --> S["sqrtsoftplus(logits)<br/>（评分）"]
  S --> B["+ correction bias<br/>（仅参与 top-k 选择，不进归一化）"]
  B --> K["noaux_tc top-k 选择"]
  K --> N["对原始 sqrtsoftplus 分数归一化<br/>→ w_route [T,K]（不含 scaling）"]
  N --> P["EPLB 逻辑→物理查表"]
  P --> TI["topk_idx [T,K] int32<br/>（全局物理槽位 0..E_physical-1）"]
  S -. 原始分数用于归一化 .-> N
```

- 评分：`sqrtsoftplus`（不是 softmax，不是 sigmoid+correction-bias 的 V3 写法；DeepSeek-V3 常见 gate 为 `sigmoid + correction bias`，本仓使用 `sqrtsoftplus + noaux_tc`，不要按 V3 经验误读）。
- `correction bias` 只用于 **top-k 选择**，不进入 `w_route` 归一化。
- `w_route` 对原始 sqrtsoftplus 分数归一化，不含 `routed_scaling_factor`；`routed_scaling_factor` 在 SwiGLU 后、per-token cast 前乘入（见 §5.0）。
- `topk_idx` 是**全局物理槽位 id**（`0..E_physical-1`），逻辑→物理查表在 `gate_forward` 内完成。
- 受控扰动：环境变量 `gate_force_random` / `gate_force_random_cp` 注入随机性；`DEEPINFER_FORCE_IMBALANCE_RATIO`（`simulated_moe_imbalance`）会走 `_get_selections_by_factor` 分支，直接生成偏斜随机 top-k，**绕过 sqrtsoftplus+noaux_tc 打分**；两者是 profile 期人为偏斜机制，走不同代码路径，不应同时启用（同时开启无意义），生产环境都应关闭。这些**不是**生产路由逻辑。

## 5. 普通路径：dispatch → grouped GEMM → combine

这是主链路。

```mermaid
flowchart TD
  IN["hidden_states [T,H]"] --> G["gate_forward"]
  G --> TK["topk_idx [T,K] / w_route"]
  TK --> DP["dispatch（DeepEP all-to-all）<br/>permute 在 vendor 内"]
  DP --> P["psum_num_recv_tokens_per_expert<br/>len = E_local_r+1（均匀时）"]
  DP --> WW["dispatched_topk_weights [M] = w_dispatch"]
  DP --> X["dispatch 输出 x [M,H]<br/>（FP8 或 BF16，取决于 mma_type）"]
  X --> GU["grouped GEMM gate_up [M,2I]"]
  GU --> SW["SwiGLU → [M,I]"]
  SW --> SC["× w_scaled_dispatch（[M] FP32 广播）"]
  SC --> PC["per-token cast → FP8/BF16"]
  PC --> DN["grouped GEMM down → [M,H]"]
  DN --> CB["EPBuffer.combine（归约+shared 加项，一次调用）"]
  SH["shared expert：hidden_states → gate_up→SwiGLU→down → [T,H]<br/>compute stream；与 comm stream 的 dispatch/combine 并发<br/>limit_num_sms 仅 shared 执行期扣减 SM，结束恢复"] --> CB
  CB --> OUT["[T,H] BF16"]
  CAP["ep_buffer.capture()（虚线=控制）"]
  DP -.-> CAP
  SH -.-> CAP
  CB --> W["current_stream_wait（显式事件等待）"]
  W --> OUT
```

### 5.0 张量形状表

| 阶段 | shape | dtype | 备注 |
|---|---|---|---|
| 输入 `hidden_states` | `[T,H]` | BF16 或 (FP8, scale) | gate 使用前者的 BF16 副本/反量化；expert GEMM 与 dispatch 可用 FP8 |
| `topk_idx` | `[T,K]` | int32 | 全局物理槽位 id |
| `topk_weights`（`w_route`） | `[T,K]` | FP32 | 归一化后，**不含** `routed_scaling_factor` |
| `dispatched_topk_weights`（`w_dispatch`） | `[M]` | FP32 | dispatch 展开后的 `w_route` |
| `w_scaled_dispatch` | `[M]` | FP32 | SwiGLU 后、cast 前乘入（= `w_dispatch * routed_scaling_factor`） |
| dispatch 输出 `x` | `[M,H]` | BF16/FP8(+scale) | `M=0` 时为空张量 |
| gate_up GEMM 输出 | `[M,2I]` | — | 前 `I` 为 gate、后 `I` 为 up（w1/w3 拼接顺序一致） |
| SwiGLU 后 | `[M,I]` | — | 逐行乘 `w_scaled_dispatch`（[M] 广播） |
| down GEMM 输出 | `[M,H]` | BF16/FP8 | — |
| `psum_num_recv_tokens_per_expert` | `[E_local_r+1]` | int（device） | 前缀和；`M=0` ⇔ `psum[-1]==0`（全零，相邻项全相等）；局部相邻相等只代表该槽位空；device tensor，禁止 forward 内 `.cpu()/.item()` |
| shared 输出 | `[T,H]` | BF16 | 作为 `combine(bias=...)` 的 shared 加项 |
| combine 输出 | `[T,H]` | BF16 | 按原 token 序归约 |

**`M=0` 时的执行流**：grouped GEMM 走空区间（按空张量处理）；shared expert 仍照常计算；combine 仍必须执行并加 shared 加项（不能因 `M=0` 跳过 combine，否则 shared 漏加）。

### 5.1 dispatch：permute 在 vendor 内

`dispatch` 把 `[T,H]` 按 `topk_idx` 展开成 `[M,H]`，返回 handle（含 `psum`、`dispatched_topk_weights` 等）。本仓**不做** argsort/permute，这些在 DeepEP 的 all-to-all 内部完成。

### 5.2 专家 FFN：两个 grouped GEMM 包 SwiGLU

`routed_experts_forward`：

- gate_up：grouped GEMM，`[M,H] → [M,2I]`（w1=gate 前 `I`、w3=up 后 `I`）
- SwiGLU：`[M,2I] → [M,I]`
- 乘 `w_scaled_dispatch`（[M] FP32 广播）→ per-token cast（FP8 用 UE8M0 scale）
- down：grouped GEMM，`[M,I] → [M,H]`

### 5.3 shared expert：不进 all-to-all，与通信并行

- 输入：本 rank `hidden_states [T,H]`（本地序，与 combine 输出同序）。
- 计算：gate_up → SwiGLU → down，得到 `[T,H]`。
- 执行流：在 compute stream，与 comm stream 上的 dispatch/combine **并发**；routed grouped GEMM 可能同 compute stream，不表示 shared 与 routed GEMM 并发。
- `limit_num_sms`：目的是在 shared GEMM 与 combine 通信重叠时，为 combine 通信内核保留 SM 预算，防止 shared GEMM 独占 SM 造成 combine 长尾；仅在 shared 执行期临时扣减 GEMM 可见 SM，shared 结束后恢复。
- 汇合：`EPBuffer.combine(..., bias=shared_hidden_states)` 的 `bias` 参数即 shared 输出加项——这是**本仓封装参数**（非 DeepEP 原生），一次 API 调用内部完成“归约 + shared 加项”，不是两个独立 kernel。

### 5.4 combine：按原序归约

`combine` 用 dispatch handle 把 `[M,H]` 按原 token 序归约回 `[T,H]`，并加 shared 加项。`bias=` 传入的是 `shared_hidden_states`。

### 5.5 同步模型：stream/event，不是每层 device synchronize

主 forward 被 `forbid_cuda_sync()` 包裹（禁止 `.item()` / `.cpu()` 等隐式同步）。同步靠 stream/event：`ep_buffer.capture()` 记录事件，`current_stream_wait` 显式等待。

## 6. Mega-MoE 融合路径

```mermaid
flowchart TD
  IN["hidden_states [T,H]"] --> G["gate_forward<br/>→ bf16_mega_gate"]
  G --> TK["topk_idx / w_route"]
  TK --> MF["mega_moe_forward<br/>写/绑定 SymmBuffer 路由元数据"]
  MF --> CP{"FP8 激活 data/scale<br/>指针在 SymmBuffer.x/x_sf 内?"}
  CP -- 否 --> CPY["拷入 SymmBuffer"]
  CP -- 是 --> FK
  CPY --> FK["mega_moe_func（vendor kernel）"]
  FK --> OUT["[T,H] BF16"]
```

启用条件（三者和）：

- `PLATFORM.is_gpu or mma_type == "fp8xfp4"`：非 GPU 平台（如 Ascend）只有 `fp8xfp4` 满足此条，`fp8xfp8`/`bf16xbf16` 在非 GPU 平台回退普通路径；NVIDIA 平台三种精度组合都可启用 Mega。
- `mma_type ∈ {fp8xfp4, fp8xfp8, bf16xbf16}`
- `PG.is_within_nvl_domain(EP group)`

> Mega 是普通路径的性能替代：它**不调用 `EPBuffer.combine`**，combine 的 `bias` 参数位在 Mega 路径下不会出现；shared 的融合完全由 `mega_moe_func` 内核内部承担。gate 仍在 `mega_moe_func` 之外。

### 6.1 SymmBuffer 与输入准备顺序

1. `gate_forward` 产出 `topk_idx` / `w_route`；
2. `mega_moe_forward` 把路由元数据写入/绑定 SymmBuffer；
3. FP8 时确保激活 `data/scale` 指针落在 `SymmBuffer.x / SymmBuffer.x_sf` 内；不在则拷入；
4. 调用 `mega_moe_func`。

补充：SymmBuffer 视图在捕获期必须固定；切换 spec/指针会触发重捕获。

流/事件同步由 `mega_moe_func` 与 SymmBuffer 内部保证，Python 层不显式 `current_stream_wait`（与普通路径 §5.4 的显式 wait 形成对照）。

### 6.2 量化不是「FP8 MoE」一句话能概括

| mma_type | 激活 | 权重 | Mega 函数 |
|---|---|---|---|
| `fp8xfp4` | FP8 (E4M3) | MXFP4 (E2M1) | `fp8_fp4_mega_moe` |
| `fp8xfp8` | FP8 (E4M3) | FP8 (E4M3) | `fp8_fp8_mega_moe` |
| `bf16xbf16` | BF16 | BF16 | `bf16_mega_moe` |

- 激活：per-token（或 per-32 block）scale，UE8M0。
- 权重：per-32 UE8M0 scale，沿 K 维 per-column，TMA-aligned column-major（存储布局，非计算 dtype）。

## 7. 权重加载与布局重排

- `hugging_face/weights.py` 负责 HF 权重 → 运行时布局。
- routed expert：`w1`（gate）、`w3`（up）拼接为 `[2I, H]`（前 `I` gate、后 `I` up，与 SwiGLU 切分一致）；down `w2` 为 `[H, I]`。运行时按物理槽重排为 `[n_local, out, in]` 转置布局（gate_up 的 `out=2I`，down 的 `out=H`），scale 同序配对（per-32 UE8M0）。
- shared expert：`w1/w3` 同样合并为 `[2I,H]`，但 shared 不参与物理槽重排（per-rank 单份）。
- FP4 权重以 packed int8 容器存储（仅存储容器，不是 int8 计算）。
- Mega 重排（TMA-aligned column-major scale）只在 `use_mega_moe=True` 时发生；切换普通/Mega 需重新加载权重，`post_load_weights` 的融合布局与普通布局不共存。

## 8. CUDA Graph 与 EPLB：两条会改变“物理事实”的横切线

### 8.1 图覆盖边界

- 只捕获 **decode**（固定 shape），prefill 走 eager。
- 桶：`1,2,4,…` 起，之后按 `DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL`（默认 8）步进；具体桶序列以 `cuda_graph_runner.py` 的桶生成函数为准。
- 超过最大桶：直接抛异常，**不静默退化 eager**。
- 捕获期 SymmBuffer 视图固定；EPLB 重排、环境变量改变 `E_physical` 等会触发重捕获。

### 8.2 EPLB 是“图外维护事件”

```mermaid
flowchart TD
  ST["每步 dispatch 统计更新（图内，实线）"] --> CK{"重排周期判断<br/>（图外，步间，虚线）"}
  CK -- 未到 --> ST
  CK -- 到 --> SY["按重排协议同步/排空在途请求<br/>（allow_cuda_sync，必要时 synchronize）"]
  SY --> RS["重排：mirror / shuffle 权重"]
  RS --> MP["映射改变（physical→logical）"]
  MP --> INV["旧图失效 → 重捕获"]
  INV --> ST
```

EPLB 重排不仅改变 physical→logical 的**语义映射**，还改变权重在设备上的**物理地址**；CUDA Graph 捕获时内核参数中的指针/偏移/事件依赖已被固化，地址一变旧图即失效。因此重排必须与图重捕获绑定，不只是“更新映射表”。

## 9. 汇合：回到 decoder layer

MoE 输出 `[T,H]` → 残差加回 → 下一子层。MHC/HC 在残差流上做混合（`普通 add_(residual)` / `HC post` / `MHC mix`），MoE 本身不感知。

## 10. 环境变量速查

| 变量 | 默认 | 作用域 | 影响路径 | 调试/生产 |
|---|---|---|---|---|
| `DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL` | 8 | decode 图桶步进 | 两者 | 生产可调 |
| `DEEPINFER_USERBUFFER_COMM_SMS` | — | 通信 SM 预算 | 两者 | 生产可调；若改变捕获期 SM 视图/约束则需重捕获（以实现为准） |
| `DEEPINFER_NCCL_NUM_SMS` | — | NCCL SM 预算 | 两者 | 与上一项叠加，生产可调 |
| `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS` | — | 覆盖冗余专家数 | 两者 | 需重启进程（buffer 容量/权重范围按旧值分配，重启后首次建图自然用新值，与 EPLB 重捕获是两条独立路径） |
| `DEEPINFER_DISABLE_SYNC_GUARD` | 0 | 关闭同步保护 | 两者 | 仅调试 |
| `DEEPINFER_BATCH_INVARIANT` | — | 批不变性模式（固定批内计算路径，避免批大小变化引起数值差异） | 两者 | 调试/精度排查 |
| `DEEPINFER_FORCE_IMBALANCE_RATIO` | — | 模拟路由偏斜 | gate | 仅 profile/调试（绕过打分） |
| `gate_force_random` / `gate_force_random_cp` | — | 随机路由扰动 | gate | 仅 profile/调试 |

## 11. 故障排查对照表（按阶段分组）

### gate

| 症状 | 原因 | 排查 |
|---|---|---|
| 路由结果异常 | 逻辑/物理编码域混用 | 确认 `topk_idx < E_physical`（全局物理槽位） |
| 权重归一化数值不对 | 误把 correction bias 或 `routed_scaling_factor` 计入 `w_route` | bias 只选 top-k；scaling 在 SwiGLU 后乘 |
| `routed_scaling_factor` 重复乘 / 漏乘 | 把 `w_scaled` 当 `w_route` | 普通/Mega 都在 SwiGLU 后 cast 前乘 |
| EPLB 后 `topk_idx` 变化 | 逻辑→物理映射改变 | 查表在 gate 内，属预期 |

### 权重配置

| 症状 | 原因 | 排查 |
|---|---|---|
| `physical experts % ep_size != 0` | 构造期硬断言不通过 | 当前实现要求整除+均匀分配（非可选条件） |

### dispatch

| 症状 | 原因 | 排查 |
|---|---|---|
| `M=0` grouped GEMM 报错/越界 | 空专家区间未按空张量处理 | 查 `psum` 相邻项是否相等、`M=psum[-1]` |

### combine + shared

| 症状 | 原因 | 排查 |
|---|---|---|
| shared 重复加 / 漏加 | 混淆两条路径 | 普通路径：`combine(bias=shared)` 一次调用内部加回；Mega 路径：不调用 `EPBuffer.combine`，shared 由 `mega_moe_func` 内部融合 |
| `M=0` 时 shared 丢失 | 误跳过 combine | combine 必须执行（shared 加项依赖它） |

### 精度

| 症状 | 原因 | 排查 |
|---|---|---|
| FP4 精度异常 | scale 布局 / 沿 K 维 per-column 配错 | 核对 scale shape 与 TMA 对齐；UE8M0 是 scale 格式（8 位无符号指数，无尾数位），非激活 dtype |

### CUDA Graph

| 症状 | 原因 | 排查 |
|---|---|---|
| decode 阶段直接报错而非慢速运行 | `total_q` 超最大 graph 桶（MTP 放大） | 查 MTP 系数、`max_num_seqs`、`DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL`，增大最大桶或关 MTP |
| 切换 spec/指针后 graph 异常 | SymmBuffer 视图变化未重捕获 | 捕获期固定视图 |
| 图频繁失效 | EPLB 重排改变权重物理地址 | 查重排周期与重捕获是否排空在途请求 |

### EPLB

| 症状 | 原因 | 排查 |
|---|---|---|
| EPLB 后输出变化或图异常 | 映射改变 → 重捕获 | 与 §8.2 对照 |

### 性能

| 症状 | 原因 | 排查 |
|---|---|---|
| combine 长尾 | shared GEMM 独占 SM | 查 `limit_num_sms` / `DEEPINFER_USERBUFFER_COMM_SMS` |
