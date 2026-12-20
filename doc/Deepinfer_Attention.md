# DeepInfer Attention 路径

## 1. NVIDIA Attention 代码地图

DeepInfer Attention 并不是只看一个 `attn.py` 就能理解。它至少涉及配置、运行时模块、cache、metadata、kernel wrapper 和 vendor kernel 六层。

| 路径 | 作用 | 重点内容 |
|---|---|---|
| `deepinfer/entrypoints/llm.py` | 离线 `LLM` 用户入口 | `generate`、引擎构造 |
| `deepinfer/engine/llm_engine.py` | 请求生命周期与 step 循环 | cache 初始化、schedule/execute 边界 |
| `csrc/engine/*.cpp/.hpp` | C++ 调度与序列元数据 | block table、slot、YoCo、CP |
| `deepinfer/worker/model_runner.py` | 组批、前向与采样准备 | `load_model`、metadata 构造 |
| `deepinfer/worker/cache_engine.py` | KV/state 物理布局 | `KVCache`、`KVCacheManager` |
| `deepinfer/model_executor/models/deepseek.py` | 顶层模型装配与 forward | `DeepseekForCausalLM`、`DeepseekModel` |
| `deepinfer/model_executor/models/decoder_layer.py` | decoder 层编排 | norm、residual、Attention、MLP |
| `.../v4_modules/mla_attn.py` | MLA 权重与配置容器 | Wq、Wkv、Wv、PackedWkv、indexer |
| `.../v4_modules/attn.py` | Attention runtime 主体 | `V4Attention.forward` |
| `.../v4_modules/index_attn.py` | 稀疏索引器 | MQA logits、top-k、slot 转换 |
| `.../v4_modules/compress.py` | 压缩 KV 运行态 | C1/C2、norm、RoPE、store |
| `.../v4_modules/cross_layer.py` | KV/index 跨层共享 | source/consumer、YoCo |
| `.../layers/attention_backend.py` | FlashMLA wrapper | varlen sparse、paged decode |
| `.../layers/tilelang_ops/cuda/` | CUDA 侧小算子 | norm、RoPE、cast、store、load |
| `vendor/FlashMLA` | FlashMLA vendor kernel | sparse/prefill/decode kernel |

**关键区分：**

- `mla_attn.py` 更偏向权重形状、模块配置与参数容器；
- `attn.py` 才是运行时执行图；
- `attention_backend.py` 是 Python runtime 到 FlashMLA kernel 的边界；
- `vendor/FlashMLA` 是独立子模块，版本应与主仓提交分别记录。

推荐阅读顺序：

1. `README.md`、`deepinfer/entrypoints/llm.py`：先建立离线推理入口认知；
2. `worker/cache_engine.py`：理解 SWA、CA、ICA 三类 cache；
3. `v4_modules/mla_attn.py`：理解权重与维度；
4. `v4_modules/attn.py`：按“Q/SWA → 压缩 KV → indexer → prefill/decode → Wv/O”分段精读；
5. `v4_modules/index_attn.py`：理解索引器与最终 Attention 的区别；
6. `layers/attention_backend.py`：理解 FlashMLA 的调用契约；
7. 最后再看 `cross_layer.py`、YoCo、CP、DFlash 等横切逻辑。

## 2. 从 `generate` 到 FlashMLA 的完整调用链

用户调用 `generate` 时只提供 prompt 与采样参数。Attention 真正需要的物理地址、slot、block table 和 schedule metadata，是在 engine/worker 阶段准备好的。

```mermaid
flowchart TD
    A[LLM.generate<br/>entrypoints/llm.py] --> B[LLMEngine.step<br/>engine/llm_engine.py]
    B --> C[Scheduler.schedule<br/>csrc/engine]
    C --> D[Worker.execute_model_step]
    D --> E[ModelRunner.forward]
    E --> F[DeepseekForCausalLM.forward<br/>deepseek.py]
    F --> G[DeepseekModel.forward<br/>deepseek.py]
    G --> H[DeepseekDecoderLayer.forward<br/>decoder_layer.py]
    H --> I[attn_norm_forward]
    I --> J["V4Attention.forward<br/>attn.py:813"]
    J --> K["Q_A / KV_SWA 投影"]
    K --> L["Q_B + QK-Norm + RoPE"]
    L --> M{"存在压缩主 KV?"}
    M -- 否 --> N["仅 SWA / packed metadata"]
    N --> Q
    M -- 是 --> O["Compressor + CA store"]
    O --> P["MQA indexer<br/>logits -> top-k -> slot"]
    P --> Q
    J --> Q{"is_prompt?"}
    Q -- prefill --> R["prefill_attn_varlen_sparse"]
    Q -- decode --> S["decode_mla_mqa_sparse"]
    R --> T[FlashMLA]
    S --> T
    T --> U["Wv FP8 einsum"]
    U --> V["out_proj -> hidden_states"]
```

| 阶段 | 主要位置 | 关键动作 |
|---|---|---|
| 用户入口 | `entrypoints/llm.py` | `LLM`、`generate` |
| 引擎循环 | `engine/llm_engine.py` | cache 初始化、worker 调用 |
| 模型加载 | `worker/model_runner.py`、`models/deepseek.py` | 加载 config/weights、materialize |
| 顶层 forward | `models/deepseek.py` | 调用 `DeepseekModel` |
| 层 forward | `DeepseekModel.forward` 在 `models/deepseek.py` 逐层调用；`DeepseekDecoderLayer.forward` 在 `decoder_layer.py` | 逐层传入 cache 与 runtime |
| decoder 编排 | `decoder_layer.py` | Attention norm 后调用 `self.self_attn` |
| Attention 入口 | `attn.py:813` 起 | 解析 cache、生成/读取 metadata |
| Q/SWA | `attn.py:855` 起 | 融合或普通 Q/SWA 投影 |
| 主 KV/index | `attn.py:909` 起 | compressor store、index top-k、CA load |
| 核心 Attention | `attn.py:957` 起 | prefill/decode 分支 |
| 输出 | `attn.py:201` 起（201 为输出辅助函数定义位置，813 为 forward 入口，非调用顺序） | Wv FP8 einsum、`out_proj` |

模型加载时已经决定很多运行期分支。例如：

- 主 KV 使用 FP4 还是 MXFP8；
- 是否构造 compressor、indexer；
- Wv/Output 是否使用融合布局；
- 权重是否被预重排为 permuted weight；
- 每层采用 SWA、packed KV 还是稀疏压缩 KV。

所以，`V4Attention.forward` 中看到的很多字段并不是临时计算出来的，而是加载阶段、cache 初始化阶段或 C++ metadata 阶段已经准备好的结果。

## 3. MLA、QKV、RoPE 与输出投影

### 3.1 三类 KV 不能混为一谈

DeepInfer 中“KV”至少有三种语义：

| 名称 | 内容 | 用途 |
|---|---|---|
| SWA KV | 近期完整 MLA-KV | 滑窗注意力 |
| CA | 低秩压缩主 KV | 长上下文压缩/稀疏注意力 |
| ICA | FP4 index-K | 只用于给每个 query 选择 top-k CA 条目 |

SWA、CA、ICA 的物理布局、量化格式和生命周期不同。理解 Attention 路径时，必须分别追踪，不能把它们统一想象成传统 `K_cache`、`V_cache`。

### 3.2 主要张量形状

| 张量 | 典型形状 / 格式 | 含义 |
|---|---|---|
| `hidden_states` | `[total_q, H]`；融合路径可为 `(FP8, scale)` | decoder 输入 |
| `q_a` | `[total_q, q_lora_rank]` | Q 低秩表示 |
| `kv_swa` | `[total_q, qk_head_dim]` | SWA 的 K/V 共享表示 |
| `q_b` | `[total_q, num_heads, qk_head_dim]` | 多头 Q；尾部含 RoPE 维 |
| context | `[total_q, num_heads, head_dim_v]` 或 FP8 对 | Attention 输出上下文 |
| prefill `kv` | `[total_k_swa_cached + total_k_swa_cur + total_k_ca, 1, qk_head_dim]` | FlashMLA 连续参数 |
| `swa_cache` | byte-view `[blocks, swa_tokens_per_block, 1, 528] uint8`（等价 `[..., 512] FP8(E4M3) + [..., 16] UE8M0 scale`） | 528 为**字节行宽**，按 uint8 view 计；见 5.4 |
| `ca_cache` | byte-view `[blocks, ca_tokens_per_block, 1, 288/528] uint8`（FP4/MXFP8 量化配置二选一） | 288/528 为**字节行宽**，按 uint8 view 计；仅覆盖量化配置，BF16 配置行宽更大且随元素维变化 |
| `ica_cache` | `[blocks, idx_tokens_per_block, 1, index_bytes]` | FP4 index-K |
| `kv_ca_index` | `[total_q, topk_tokens] int32` | Prefill 为拼接索引；Decode 为物理 slot |

### 3.3 Q 路径

Q 不是一次性执行 `Q = x @ Wq`。普通路径大致如下：

1. 使用合并投影得到 Q 低秩表示和 SWA 表示；
2. 对 Q latent 做 RMSNorm；
3. 通过 `q_b_proj` 上投影成多头 Q；
4. 按配置拆分 indexer Q；
5. unflatten 成多头；
6. 执行 QK-Norm；
7. 对尾部 RoPE 维应用 RoPE。

融合路径则会调用专门的 QKV LoRA/decode kernel，把部分 norm、RoPE、SWA 写入等操作移入融合 kernel。此时 Python 层看到的 Q 可能仍是“尚未 norm/RoPE、但已完成特殊布局重排”的中间表示。

### 3.4 RoPE 布局

核心关系是：

```text
qk_head_dim = kv_lora_rank + qk_rope_head_dim
```

RoPE 只作用于每个 head / KV 向量的**尾部 rope 维**，而不是对整个 `head_dim` 做普通 Llama 式旋转。代码通常以类似下面的偏移定位 rope 区间：

```text
offset = qk_head_dim - qk_rope_head_dim
```

此外：

- 主注意力使用模型配置的 `rope_theta`；
- packed/compressed KV 路径可能使用 `compress_rope_theta`；
- indexer 可能按自身配置使用独立的 rope 维度。

因此，不能用普通 Llama/Qwen 的 GQA RoPE 心智模型直接理解 DeepInfer MLA。

### 3.5 输出侧 Wv 与 O 投影

输出侧没有传统意义上独立的 V 投影。MLA Attention context 会经过 Wv 分组变换，再进入 output projection。

> 说明：标准 MLA 中 RoPE 只作用于 Q/K 的 rope 维，attention context（V 侧）不做「反旋转」。融合 kernel 名中的 output-RoPE 指 Q 路径上的旋转处理，不等于对 attention 输出做反旋转；若在源码中看到输出侧的旋转操作，应以实际调用点确认其作用对象，不要按普通 GQA 心智模型外推。

普通路径大致是：

```text
attn_output（reshape/flatten 后：`[total_q, n_wv_group, head_per_group * head_dim_v]`）
  → DeepGEMM FP8 einsum
  → [total_q, n_wv_group, o_lora_rank]
  → flatten
  → out_proj
```

其中：

- `o_groups` / `n_wv_group` 是分组数；
- `o_lora_rank` 是每组低秩宽度，同时在 V4.1 配置命名中直接充当该组输出 head 的维度（`o_head_dim = o_lora_rank`）；

```mermaid
flowchart TD
    H["当前 hidden"] --> C["Compressor<br/>A / Gate -> norm -> RoPE"]
    C --> C1["CA token"]
    C --> C2["pre-RoPE KV"]
    C1 --> CA["ca_cache<br/>分页"]
    C2 --> K["KProject -> norm -> RoPE -> FP4"]
    K --> IC["ica_cache"]
    Q["Q_B"] --> QR["RoPE + FP4 Q"]
    QR --> DL["DeepGEMM MQA logits"]
    WP["weights_proj"] --> DL
    IC --> DL
    DL --> DS["DeepSelect top-k"]
    DS --> TK["topk_indices<br/>(logical)"]
    TK --> AE["地址编码层<br/>convert_kv_index + block table 查表"]
    CA -->|"block table"| AE
    AE --> PS["物理 slot 编码<br/>(physical_slot)"]
    PS --> FK["FlashMLA decode kernel<br/>+ SWA cache"]
```

## 4. Prefill 与 Decode：两套地址契约

Prefill 与 Decode 不是同一套地址布局的两种 batch size，而是**两个入参结构不同的 FlashMLA 接口**。分发点在 `V4Attention.forward` 内以 `is_prompt` 判断。

### 4.1 Prefill

将 SWA 索引和 CA 索引拼接后调用：

```text
prefill_attn_varlen_sparse
```

Prefill 更偏向计算密集，需要 varlen 序列布局（`cu_seqlens` / `max_seqlen`），KV 以连续工作区形式组织。

### 4.2 Decode

Decode 阶段不展开完整 KV，而是传入：

- `swa_cache + swa_slot_index`：作为主 cache；
- `ca_cache + topk slot`：作为 extra cache；
- FlashMLA schedule metadata：用于 kernel tile 调度。

核心调用为：

```text
decode_mla_mqa_sparse
```

Decode 更偏向访存密集，依赖物理 slot 与 paged cache。

## 5. 索引器：稀疏选择的入口

### 5.1 稀疏选择的整体位置

压缩主 KV 由 Compressor 产生并写入 `ca_cache`；索引器从中选 top-k，再经地址编码层转成 FlashMLA 可用的物理 slot。索引器与主 Attention 是**两个独立阶段**。

### 5.2 索引器只负责“选哪些 KV”

索引器不是最终 Attention。它负责从压缩主 KV 中选出与当前 query 最相关的 top-k 条目。

```mermaid
flowchart TD
    H["当前 hidden"] --> C["Compressor：A / Gate -> norm -> RoPE"]
    C -->|"CA token"| CA["ca_cache（分页）"]
    C -->|"pre-RoPE KV"| K["KProject -> norm -> RoPE -> FP4"]
    K --> IC["ica_cache"]
    QB["Q_B"] --> QR["RoPE + FP4 Q"]
    QR --> IDX["Indexer：logits -> top-k"]
    IC --> IDX
    IDX -->|"topk_indices（逻辑条目号）"| CV["convert_kv_index"]
    BT["block_table"] -->|"查表"| CV
    CA -. "数据源" .-> CV
    CV -->|"物理 slot 编码"| FM["FlashMLA sparse kernel"]
    QR --> FM
    CA --> FM
    FM --> WV["Wv（FP8 einsum）"]
    WV --> OP["out_proj"]
```

索引评分逻辑大致为：

```text
score = relu(q · k) * weights      # 示意：实际可能为 per-head weights 加权求和
```

Prefill 和 Decode 的索引输出语义不同：

| 阶段 | 索引器输出编码域 | 后续转换 | FlashMLA 实际消费 |
|---|---|---|---|
| Prefill | 拼接 KV 工作区内的逻辑位置 | 通常恒等；若仅为段内条目号需加 SWA 段偏移 | `indices`（逻辑） |
| Decode | **逻辑条目号** `topk_indices`（CA 条目号），不是物理 slot | `convert_kv_index` + block table 查表 | `slot_indices`（物理 slot） |
| 无效位置 | 标记为 `-1` | 转换时保留 `-1` | kernel 不做上界检查，需正确跳过 |

> 供 FlashMLA 的是**转换后的 `slot_indices`**，不是索引器原始的 `topk_indices`。6.3 中 `block_table` 入参可为空，不代表地址翻译被跳过——页块索引已折进 `indices`（见 5.2.1）。

Prefill 的 `indices` 是**相对于当前连续 KV 工作区的逻辑位置**；Decode 的 `indices` 是已经过 `convert_kv_index` + block table 转换的**物理 slot 编码**（`页块索引 × block_size + 块内偏移`），直接供 TMA 使用。两者都叫 `indices`，但编码域不同，排查 top-k 错位时须先确认当前处于哪种编码域。无效值统一为 `-1`：kernel 侧不做上界检查，`-1` 是必须严格保证的安全契约而非可选优化，越界值会导致 TMA 非法访存。

#### 5.2.1 地址编码层：索引器输出 → FlashMLA 入参

“索引器选出的 KV 条目编号”和“FlashMLA 实际拿去取数的地址”是**两个不同层次的编码**，中间隔着一层地址翻译。把这层显式画出来，才能把“索引选错了”和“地址翻译错了”分开排查：

```mermaid
flowchart TD
    subgraph L1["语义层：索引器"]
        A1["q · k logits → top-k"] --> A2["topk_indices（条目号）"]
    end
    A2 --> B0
    subgraph L2["地址编码层：convert_kv_index + block table 查表"]
        B0["逻辑条目号"] --> B1["物理页块号 × block_size + 块内偏移"]
        B1 --> B2["物理 slot 编码"]
    end
    B2 --> C0
    subgraph L3["机械层：FlashMLA kernel"]
        C0["按 slot 经 TMA 取数"] --> C1["无效项 = -1，跳过"]
    end
    BT["ca_cache block_table"] -.-> B0
    C1 -. "slot 越界 = 非法访存，kernel 不做上界检查" .-> X["安全契约"]
```

- **Prefill：不调用 decode 的那套 `convert_kv_index`。** Prefill 最终写入 `indices` 的必须是**拼接 KV 工作区内的逻辑偏移**。若索引器直接给出工作区逻辑索引，则无需任何加法（表现为“恒等”）；若索引器给出的是 **CA 段内条目号**，而工作区前面还有 SWA cached / SWA current 段，则必须在 **prefill 索引拼接 / 工作区构造阶段**加段偏移（`+ total_k_swa_cached + total_k_swa_cur`）——这个加法发生在索引拼接阶段，不是调用 decode 的地址翻译函数。这正是“逻辑 vs 物理”的粗略二分在 prefill 下容易看漏的地方。
- **Decode：必须经 block table。** top-k 选出的压缩条目号要先查 block table 得到页块，再拼块内偏移，才是 FlashMLA 可用的物理 slot 编码。稀疏模式下 `block_table` 入参可以为 `None`，是因为页块索引已经折进 `indices` 里，而不是“没做翻译”。

**故障判别法（排查 top-k 错位时先用这一刀切）：**

| 现象 | 大概率原因 |
|---|---|
| `topk_indices` 本身就不对（选中的条目语义上不相关） | 索引器问题：logits、top-k、weights_proj、ICA 内容 |
| `topk_indices` 对，但 `slot_indices` 越界 / `-1` 漏填 / attention 结果错乱 | 地址翻译问题：`convert_kv_index`、block table、slot mapping |
| 两者都对，attention 输出仍异常 | 往 FlashMLA 入参、cache 内容、dtype/scale 方向查 |

日志里把 `topk_indices` 与 `slot_indices` 分开打，并各带一个 `index_encoding` 标签（`logical` / `physical_slot`），比只打一个 `indices` 更容易定位。

**编码公式（Decode）：**

```text
先判无效：logical_entry == -1  →  直接保留 -1，不参与整除与查表
logical_block  = logical_entry // block_size        # 整除（floor）
offset_in_block= logical_entry %  block_size
physical_slot  = block_table[logical_block] * block_size + offset_in_block
```

`physical_slot` 即 `indices_in_kvcache` 的取值。注意 `-1` 不能套用上式：必须先判 `-1` 再查表，否则 `-1 % block_size` 会得到一个看似合法的下标，变成越界 TMA 取数。

**两端示例**（设 `block_size = 64`，索引器选出 3 条压缩条目）：

| 阶段 | 输入（logical） | 转换 | 写入 `indices` 的值 |
|---|---|---|---|
| Prefill | `[7, 9, 12]`（相对当前连续 KV 工作区偏移） | 恒等（工作区连续，条目号即偏移） | `[7, 9, 12]` |
| Decode | `[7, 9, 76]`（CA 逻辑条目号） | 查 block table：`7,9` 属逻辑块 0→物理块 3；`76` 属逻辑块 1→物理块 4 | `[3*64+7, 3*64+9, 4*64+12]` = `[199, 201, 268]` |
| Decode（含空洞） | `[7, -1, 76]`（第 2 条在 mask 阶段已置 `-1`） | 有效项同上；`-1` 项不查表、直接透传 | `[199, -1, 268]` |

> 注意：示例须自洽——`block_size=64` 时，若 Decode 输入是 `[7, 9, 12]`，三者同属逻辑块 0，只会映射到同一物理块（结果形如 `[199, 201, 204]`）；上表用 `76` 才会跨到逻辑块 1。要出现跨块，逻辑条目号必须跨越 `block_size` 边界（如上表的 `76`）。

`convert_kv_index` 的调用点在 `V4Attention` 的 **decode 分支**（见 4.2）：`topk_indices` → `slot_indices` → FlashMLA。**Prefill 分支（见 4.1）不调用该函数**；段内号到工作区偏移的加法在索引拼接阶段完成（见上）。

**`-1` 的传播：** 索引器侧因 mask / 长度不足产生的无效位 → `convert_kv_index` 保留为 `-1` → kernel 跳过该槽位。任何一层把 `-1` 误当成有效下标（例如先做取模或加法再判断），都会变成一次越界 TMA 取数，而不是静默得到错误结果。

### 5.3 Compressor：C1 与 C2

压缩主 KV 的核心由 `kv_compress_ratio` 控制：

| 压缩比 | 语义 | Gate |
|---|---|---|
| `kv_compress_ratio == 1` | C1，1:1 投影、无时间维压缩 | 按实现不建立 Gate |
| `kv_compress_ratio > 1` | C2，时间维压缩 | A 产生值，Gate 产生 logits |

这里的“压缩比 N”不是指 KV head 数变成 N。主注意力仍以 MLA/MQA 的 `num_key_value_heads == 1` 为前提；N 表示时间维上多个 token 被压缩成一个 CA token。

Compressor 会：

1. 累积多个 token 的特征；
2. 进行归一化/门控；
3. 写入 CA cache；
4. 保留 pre-RoPE KV 给 indexer 构造 index-K。

只修改 `Compressor.forward` 往往不够，因为 CA 长度、state、cache layout 和 index-K 构造都可能随之改变。

### 5.4 SWA 不只是性能优化

SWA 并非单纯的可选加速项。在某些层配置中，SWA 可能是唯一可用的长短上下文 KV 来源。

典型约束是：

- 关闭 SWA 时，需要有 packed KV；
- 启用稀疏注意力时，通常要求启用 SWA；
- SWA store 与 cache load 的顺序需要避免写后读竞争；
- **两个“128”要分开**：SWA **窗口长度**为 128 token（注意力只看最近 128 个 token）；SWA **持久化对齐单元**也是 128 token，但那是 chunked prefill / prefix caching 的**写入策略**，不代表 cache 物理格式以 128 token 为单元。
- 对齐公式为 `persist_end = (seq_len - 1) // 128 * 128`（预留一个 token 后向下取整到 128 的倍数）。例：`seq_len=300` → `(300-1)//128*128 = 256`，本轮落盘 256 token，尾部 44 token 留在下轮；`seq_len=200` → `(200-1)//128*128 = 128`，只落 128。不足一个完整 128-token 单元时本轮不落盘。

单个 token 进入 SWA cache 的转换流程可概括为：

```text
MLA-KV
  → norm
  → RoPE
  → FP8 cast
  → slot store
```

SWA cache 每 token 528 字节：

```text
512B FP8 data + 16B UE8M0 scale
```

CA 的量化格式由加载阶段配置（`kv_cache_dtype` 等）与硬件路径决定：

- MXFP8：约 528B/token（512B E4M3 + 16B UE8M0 scale，每 32 维一个 scale）；
- FP4：约 288B/token（FP4 配置下的压缩主 KV 行宽）。**约值**：若按 512 维 FP4（256B）+ 每 32 维一个 scale（16B）推算为 272B，288B 与 272B 的差值意味着 scale 粒度不同或另有对齐/元数据；具体 data/scale 组成与对齐须以实际 cache layout 为准。

二者是不同配置下的格式，并非所有路径同时启用，也不应把 FP4 视为 CA 的默认格式；脱离 `kv_cache_dtype` 谈“CA 行宽”没有意义。

## 6. Cache、分页机制与 FlashMLA Backend

### 6.1 有 Paged KV，不等于名为 PagedAttention

源码中确实存在：

- block table；
- slot mapping；
- `load_paged_kv_cache`；
- paged CA/ICA layout；
- state slot 中的 SWA 窗口存储。

但主 LLM Attention kernel wrapper 采用的是 FlashMLA sparse 接口。例如 decode 路径会调用 `flash_mla_with_kvcache` 相关接口，并使用预转换的 index 访问 cache。

因此更准确的说法是：

- **DeepInfer 使用分页 KV cache；**
- **主 Attention 后端是 FlashMLA；**
- **不应把本仓描述成集成了 vLLM 的 PagedAttention。**

### 6.2 三类 Cache 的组织

`KVCache` 中可看到多个 view，重点包括：

- `swa_cache`
- `swa_state`
- `ca_cache`
- `ca_state`
- `ica_cache`
- `ica_state`

CA 与 ICA 的跨层共享可以解耦：某一层可以复用另一层的 CA，但使用不同的 index-K 来源；也可以共享 index module，却使用不同的主 KV 映射。

排查显存或数值问题时，至少要同时打印：

```text
layer_id
source_layer_for_ca
source_layer_for_ica
cache_data_ptr
cache_shape
cache_stride
slot_mapping
block_table
topk_indices         # 索引器输出，index_encoding = logical
slot_indices         # 地址编码层输出，index_encoding = physical_slot
```

只看层号通常会误判共享关系。`topk_indices` 与 `slot_indices` 属两个编码层次（见 5.2.1），分开打、各带 `index_encoding` 标签，才能区分“索引选错”与“地址翻译错”；Decode 下两者应能按 block table 对上；Prefill 下 `slot_indices` 通常不存在，或恒等于 `topk_indices`，此时不必单独打印，但应在日志里标明 `index_encoding=logical`。

### 6.3 FlashMLA 接口契约（NVIDIA）

NVIDIA 主 Attention wrapper 主要落在三个 FlashMLA 入口上。下表按“入参类别”归纳，参数名与顺序以 vendor 头文件为准，不在此逐字复述：

| 入口 | 阶段 | 关键入参类别 | indices 编码域 | cache 参数 | 输出 |
|---|---|---|---|---|---|
| `flash_mla_sparse_fwd` | Prefill | q、kv（连续工作区）、indices、sm_scale | logical（工作区内偏移） | 连续 KV，无 block table | attention 输出（BF16 / FP8+scale，视路径） |
| `flash_mla_with_kvcache` | Decode | q、k_cache、block_table（**可空**，见下）、cache_seqlens、indices、schedule metadata | physical_slot | paged：SWA 为主 cache，CA 为 extra cache | 同上 |
| `fused_norm_rope_attn_rope_cast` | Prefill / Decode | 融合 norm+RoPE+attn+RoPE+cast 的组合入参 | 同被替代的普通路径 | 依赖预重排权重与特定 layout | 可能是 FP8 + scale（见 6.5） |

两个易误读点：

- 稀疏模式下 `block_table` 入参可以为 `None`——因为页块索引已折进 `indices` 的编码里，**不等于“没做地址翻译”**（见 5.2.1）。
- schedule metadata 是 kernel tile 调度的输入；形状或 topk_length 变化后复用旧 metadata 会静默用错切分。

### 6.4 配置到执行路径的决策表

排查“为什么走了另一条路径”时，按下表逐项核对，而不是只看单个开关：

| 维度 | 取值 | 影响 |
|---|---|---|
| `kv_cache_dtype` | MXFP8 / FP4 / BF16 | CA 行宽（528B / 288B / 更大）、scale 粒度 |
| `kv_compress_ratio` | 1（C1）/ >1（C2） | 是否建立 Gate、CA 长度 |
| `use_fused_norm_rope_attn_rope_cast` | on / off | 权重是否预重排、Q 是否预 norm/RoPE、输出 dtype |
| `is_prompt` | true / false | `prefill_attn_varlen_sparse` vs `decode_mla_mqa_sparse` |
| packed KV | on / off | 关闭 SWA 时的替代 KV 来源 |
| SWA | on / off | 稀疏注意力的常见前置条件；关闭需有 packed KV |
| 模型版本 | V4.0 / V4.1 / V4.1F | 融合路径与 MXFP8 记录可用性 |
| 硬件架构 | SM90 / SM100 | **按 FlashMLA 版本分叉**：新版已移除 Hopper（SM90）兼容，SM90 须走旧版 FlashMLA 或普通路径；MXFP8 记录仅 SM100 |
| CP | on / off | mirror layout、all-gather、reverse index |
| YoCo | on / off | consumer 层共享 hidden / CA |
| engine type | — | 影响融合路径与 paged layout 可用性 |

命中结果只有三类：**Python wrapper 层**的普通路径（`prefill_attn_varlen_sparse` / `decode_mla_mqa_sparse`）、**融合 wrapper**（`fused_norm_rope_attn_rope_cast`）、以及被上述条件挡回的退化路径。注意 wrapper 名与 vendor kernel 入口名不在同一层：wrapper 是 DeepInfer Python 侧封装，vendor 入口是 `flash_mla_sparse_fwd` / `flash_mla_with_kvcache`（见 6.3），排查时不要混用。

### 6.5 普通路径 vs 融合路径对照

`use_fused_norm_rope_attn_rope_cast` 一类开关并不意味着“所有算子都进入一个 CUDA Graph”。它会改变 kernel 之间的数据契约：

| 对照项 | 普通路径 | 融合路径 |
|---|---|---|
| Q 的 norm / RoPE | Python 层显式完成 | 可能保持未 norm/RoPE，移入 kernel |
| 权重 layout | 常规 | Q_b 预重排（permuted） |
| 被移入融合 kernel 的显式算子 | norm / RoPE / cast 在 Python 层显式调用 | norm / RoPE / cast 等不再在 Python 层显式调用，改由 kernel 内部完成 |
| 输出 dtype | BF16（或 BF16 RoPE 分段） | 可能是 FP8 + scale（仅限支持架构与模型配置） |
| SWA store | 独立写入 | 可能在融合 kernel 内完成 |
| SWA store 与 cache load 顺序 | 需显式排布 | 由融合 kernel 内部保证 |
| shape / stride / 对齐要求 | 常规 | 更严格，不保证静默退化 |

输出 dtype 的架构门槛（**按 FlashMLA 版本分叉**，不是同一版本内并存）：`2026.09.30` 之后的版本（按 vendor 发布口径理解为发布日期）已移除 Hopper 与 V4.0 及更早模型兼容，MXFP8 记录仅 SM100 启用；因此 SM90 / ROCm / 旧模型不是命中新版融合 kernel，而是走**旧版 FlashMLA 或普通路径**，输出可能是 BF16 或 BF16 RoPE 分段。

确认实际命中的是普通还是融合路径，优先看三样：实际 wrapper 名、输出 dtype、权重是否 permuted。比较性能前先确认这一点，否则数字不可比。

### 6.6 版本记录模板

vendor 与 FlashMLA 版本建议分开记录，按下表留存，便于复现路径判断：

| 主仓 commit | FlashMLA commit | 模型配置 | 硬件架构 | 命中路径 | 输出 dtype |
|---|---|---|---|---|---|
| （按实际填写） | （按实际填写） | V4.x / 压缩比 / cache dtype | SM90 / SM100 | 普通 / 融合 | BF16 / FP8+scale |

本表为空白模板，不预设具体 commit 对应关系。

## 7. Metadata 与 Cache 生命周期

第 2 章的调用链从 Scheduler 直接跳到 `V4Attention.forward`，中间缺失的是“运行期元数据怎么来、cache 怎么活”这一段。本章只给出结构与读码入口，不逐函数展开。

### 7.1 元数据的来源与流向

`csrc/engine` 侧生成调度与地址类元数据，`forward` 消费：

| 元数据 | 作用 | 消费方 |
|---|---|---|
| `block_table` | 逻辑块 → 物理页块映射 | 地址编码层（5.2.1）、FlashMLA decode |
| `slot_mapping` | token → cache slot | SWA / CA / ICA store |
| `seq_lens` / `cache_seqlens` | 各序列已缓存长度 | decode kernel |
| `cu_seqlens` / `max_seqlen` | varlen 分段的偏移与最大长度 | prefill kernel |
| top-k index | 索引器结果（逻辑域） | Decode 经 `convert_kv_index`；Prefill 通常直接使用工作区逻辑索引 |
| schedule metadata | kernel tile 调度 | FlashMLA decode |
| YoCo / CP 字段 | 共享与并行相关 | 对应横切逻辑 |

读码顺序建议：先看 `csrc/engine` 里调度产物的结构定义，再看 `Worker` / `ModelRunner` 如何把它转成 `forward` 的入参，最后看 `V4Attention` 内的消费点。

### 7.2 KVCacheManager：分配、回收、复用

SWA / CA / ICA 三类 cache 的分配与回收由 `KVCacheManager` 统一管理，三类 cache 的生命周期并不一致：

- **SWA cache**：随序列存活，写入受 128-token 单元对齐约束（见 5.4）；
- **CA cache**：跨层可共享，释放时机依赖 consumer 层是否仍引用；
- **ICA cache**：索引用途，与 index-K 来源绑定。

### 7.3 写入顺序：prefix caching / chunked prefill

三类 cache 的写入顺序在 prefix caching 与 chunked prefill 下尤其关键。需要关注的顺序约束：

1. CA 写入（Compressor 产出）；
2. SWA 落盘（受 128-token 单元对齐，不足本轮不落盘）；
3. slot 复用（依赖回收与引用计数）。

顺序颠倒或复用判断错误，表现为数值异常而非崩溃，排查时应同时核对 `slot_mapping`、`block_table` 与 `source_layer_for_*`。

### 7.4 跨层共享与释放时机

CA / ICA 的跨层共享（见 6.2）意味着“某层 cache 是否可释放”不能只看本层。source / consumer 解析结果决定释放时机；只看 `layer_id` 通常会误判共享关系。

### 7.5 异步 stream / event 同步点

cache store 与 kernel load 可能处于不同 stream，同步点需要显式确认。SWA store 与 cache load 的顺序若未正确同步，会出现写后读竞争（见 5.4）。

### 7.6 横切关注点索引

以下内容属并行与调度子系统，不在本文展开，仅留读码入口：

- **TP / EP / DP / CP**：head、KV cache、state 的切分方式；CP 的 mirror layout、all-gather、reverse index 主要用于 prefill，每个 rank 仍有自身 KV / state（并行切分与共享关系见 6.4 决策表 CP / YoCo 行及本节）。
- **YoCo**：consumer 层可共享 hidden / CA，增加 cache / share / metadata 复杂度。
- **CUDA Graph**：decode metadata / graph timer 存在；padding、shape 变化、batch-invariant 可能影响路径与重捕获。
- **DFlash**：属独立入口，与 Attention 路径的关系以实际调用点为准。
