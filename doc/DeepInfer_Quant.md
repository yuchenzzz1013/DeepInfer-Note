# DeepInfer 量化与精度学习材料



## 核心结论

1. DeepInfer 主路径不是先加载完整 BF16 模型再统一量化，也不是推理前把整个模型显式反量化为 BF16。权重通常以发布 checkpoint 中的低精度数据常驻；scale 负责解释数值、打包和布局变换，kernel 按 scale 直接完成缩放乘加。

2. 主路径可概括为：权重低精度常驻，激活动态量化，GEMM/注意力内部按 scale 计算，层边界回到 BF16 或保持 FP8 中间表示。非专家的普通线性层通常以 FP8 激活 × FP8 权重为默认路径；部分 GEMM 入口也支持 FP8 激活 × FP4 权重，因此 FP4 权重并不只出现在路由专家中。当前官方公开支持的 FP4 主路径主要在 SM100 / Ascend 950；SM90 等无原生 FP4 Tensor Core 的平台需要将权重转换为 FP8 或采用替代计算路径。GEMM 输出常见为 BF16，具体取决于 kernel 与中间表示。Indexer 的 Q/K 在参与点积前均以 E2M1 表示，scale 为 per-32 UE8M0。

3. 显式运行时量化主要发生在三处：激活进入 FP8 GEMM 前按 per-token 语义、每 32 通道一组量化为 E4M3 + E8M0；KV 写入缓存前按组量化；Indexer Q/K 在融合 kernel 中量化为 E2M1 + E8M0。

4. “FP4”不是完整描述，必须同时记录数据 dtype、量化粒度和 scale dtype：
   - 路由专家权重、Indexer KV：E2M1，每 32 元素，E8M0 scale，属于 MXFP4 口径。
   - 主 KV 可选 FP4：E2M1，每 16 元素，E4M3 scale。
   - SWA KV 可选 FP8：E4M3，每 32 元素，E8M0 scale（528 B/token 的 MXFP8 格式）；社区也可能把该组合称为 MXFP8，本文为区分主 KV 而称 FP8 KV，不把命名差异视为事实对错。

## 精度路径总览

```mermaid
flowchart LR
  CK[Checkpoint
  FP8 E4M3 / FP4 E2M1
  + scales] --> LD[权重加载
  解释 scale
  repack / transpose]
  LD --> W[低精度权重常驻]

  H[Hidden states
  通常 BF16] --> AQ[激活动态量化
  E4M3 + E8M0
  per-token / per-32]
  AQ --> G1[普通 GEMM
  FP8 x FP8
  scale 融合]
  W --> G1
  G1 --> O1[BF16 或 FP8 中间结果]

  O1 --> MOE[路由专家
  FP8 x FP4]
  MOE --> SW[SwiGLU + clamp
  + 路由权重]
  SW --> AQ
  MOE --> O2[BF16]

  O1 --> ATT[Attention
  Q/KV/norm/RoPE]
  ATT --> KQ[KV / Indexer Q
  写入或融合 cast]
  KQ --> CACHE[三种低精度 cache]
  CACHE --> FA[FlashMLA / Indexer
  kernel 内消费 scale]
  FA --> ATT
  ATT --> HEAD[LM head / logits]
  HEAD --> SAM[采样
  FP32/整数路径]
  SAM --> TID[Token ID]
```

## 量化、反量化与精度变化

### 量化公式

对一组元素，可抽象为：

```text
s_g = encode_scale(a_g)
ŝ_g = decode(s_g)
q_i = Q(ŝ_g * x_i)
x̃_i = q_i / ŝ_g
```

其中：

- `a_g` 通常由组内绝对最大值决定。
- `Q` 表示到 E4M3 或 E2M1 码本的饱和舍入。
- `ŝ_g` 是 kernel 实际使用的 scale 乘数。
- E8M0 scale 只保存指数，常见策略为 `ceil(log2(amax/code_max))`，偏向避免溢出，但会增大小值相对误差。
- E4M3/E2M1 本身包含符号和零，不需要 INT8 风格的 affine zero point。

### “反量化”的三种含义

| 语义 | 实际过程 | 是否生成同形状 BF16 张量 |
|---|---|---|
| logical dequant | kernel 读取 code 并乘 scale，得到有效值后参与计算 | 否 |
| fused dequant | scale 融合于 GEMM/attention 主循环或 epilogue | 通常否 |
| explicit dequant | 参考函数或兼容路径将 cache 转成 BF16 | 是 |

因此，主路径中的 `weight_dequant = dequant(packed_weight)` 不应被理解为必经步骤。

### 误差传播

忽略高阶项，线性层扰动可近似为：

```text
ΔY ≈ ΔX·W + X·ΔW
```

深层传播可抽象为：

```text
δh_L ≈ Σ_l J_{l→L} · ε_l
```

但实际输出不能只用连续误差解释：

- RMSNorm 改变幅度，同时保留方向误差。
- 残差连接可能累积或抵消误差。
- Softmax 会放大或重分配 logit 差异。
- MoE top-k 的小分数差可能改变专家选择，使后续计算图发生变化。
- Indexer top-k 的变化可能改变主注意力可见的 KV 集合。
- Sampler 会将 logits 扰动转化为 token ID 变化。

## KV 与 Indexer 精度路径

```mermaid
flowchart LR
  KV[BF16 K/V
  norm/RoPE 后] --> G{目标格式}
  G -->|SWA KV FP8| F8[E4M3 数据
  E8M0 scale
  每 32 元素]
  G -->|主 KV FP4| F4[E2M1 数据
  E4M3 scale
  每 16 元素]
  G -->|Indexer| IDX[E2M1 数据
  E8M0 scale
  每 32 元素]

  F8 --> C1[(528 B/token
  512 B data + 16 B sf)]
  F4 --> C2[(288 B/token
  256 B data + 32 B sf)]
  IDX --> C3[(68 B/token
  64 B data + 4 B sf)]

  C1 --> R1[FlashMLA kernel 内读 scale]
  C2 --> R1
  C3 --> R2[FP4 MQA logits + top-k]
  R1 --> A[attention output]
  R2 --> A
```

KV 读取不等于必须先显式转成 BF16。FlashMLA 与 Indexer 可以直接消费 packed data + scale。分析 KV 精度时，应分别讨论：码本舍入误差、scale 量化误差、cache layout，以及最终 attention 输出误差。

## 学习路线

### 第一轮：只标 dtype

先不进入 kernel，沿以下路径标出数据类型：

```text
hidden → activation cast → GEMM → output
       → KV cast → cache → attention
       → logits → token ID
```

重点回答：

- 哪里是 BF16？
- 哪里出现 FP8？
- 哪里出现 FP4？
- GEMM 输出回到什么 dtype？
- token ID 是否有“dequant”概念？

### 第二轮：追 scale 生命周期

| 张量 | data dtype | group size | scale dtype | 是否显式 cast |
|---|---|---:|---|---|
| 普通激活 | E4M3 | 每 32 通道 | E8M0 | 是 |
| 普通权重 | E4M3 | 常见 32×32 block | E8M0 | 主路径否 |
| 路由 expert weight | E2M1 | 每 32 元素 | E8M0 | 主路径否 |
| SWA FP8 KV | E4M3 | 每 32 元素 | E8M0 | 路径相关 |
| 主 FP4 KV | E2M1 | 每 16 元素 | E4M3 | 路径相关 |
| Indexer KV | E2M1 | 32 | E8M0 | 通常否 |

重点关注：

- scale 从哪里读取？
- scale 的 logical shape 与 packed shape 是否相同？
- 是否存在 transpose、repack、interleave？
- scale 是在 Python 层转换，还是直接传入 kernel？
- 同一元素组的 data 与 scale 是否使用一致的内存解释？

### 第三轮：区分连续误差与离散分叉

连续误差记录：

```text
amax / RMS
scale exponent
code rounding error
clipping / saturation rate
MAE / MSE / cosine / SNR
```

离散分叉记录：

```text
MoE expert IDs
Indexer top-k IDs
logits top-k set
sampled token ID
generated prefix length
```

连续误差小但离散结果不同，并不矛盾。只要关键阈值附近的选择发生变化，后续计算图就可能完全不同。

## 一句话记忆

DeepInfer 的量化主路径是：**权重以发布时的 FP8/MXFP4 常驻；激活与 KV 在需要时动态量化；GEMM 和注意力 kernel 通过分组 scale 直接计算；层边界回到 BF16 或保持 FP8 中间表示。**精度变化由码本、scale、group size、clamp 共同决定，最终是否被放大取决于 attention、MoE routing 与 sampling。
