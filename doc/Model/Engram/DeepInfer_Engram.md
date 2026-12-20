# Engram



---

## 0. 先记住三句话

**第一句：Engram 不是"算答案"，而是"查字典"。**
它把「这个位置后面通常接什么」这类**局部、静态、高复用**的知识，从注意力的隐式记忆里拿出来，变成一次显式的哈希表查找。

**第二句：地址是算出来的，不是学出来的。**
token 进来后，Engram 做的是：压缩 token → 取最近 n-gram → 哈希成行号 → 跨卡取一行 → 投影 → 门控写回。
全程没有 softmax、没有 top-k、没有相似度计算。

**第三句：MoE 是条件计算，Engram 是条件记忆。**
MoE 要先算 router、再跑专家；Engram 是先算地址、再取一行。
前者要"算"，后者要"查"。

---

## 1. Engram 要解决什么问题？

注意力机制很强，但它有一个隐含负担：
很多**局部、静态、高复用**的模式，比如常见短语、固定搭配、局部语法习惯，也要靠注意力在隐空间里反复学、反复算。

Engram 的想法是：
**这类知识不该全让注意力隐式记住，而应该做成一张可查的表。**
模型看到当前上下文，算出"该查哪一行"，把那一行取回来，再决定要不要写回 hidden states。

所以 Engram 的核心不是"更大的计算"，而是"更直接的记忆访问"。

---

## 2. 一个类比：它不是 MoE，也不是 RAG

| 机制 | 它怎么找东西 | 和 Engram 的分界 |
|---|---|---|
| MoE | 学一个 router，算 top-k 专家 | 条件**计算**；通信依赖 router 结果，不能提前发 |
| PKM | 可学习乘积键，软选 top-k | 也是大表查表，但要算相似度；Engram 是零算术硬定位 |
| RAG | 向量检索外部语料 | 记忆在磁盘、按语义近似取，可热更新但慢且不可微 |
| Hash Embedding | 特征哈希固定桶 | Engram 在其上加了多头、多阶、上下文门控 |
| **Engram** | **哈希算地址，直接取行** | **条件记忆：地址确定，可预取** |

一句话：
**Engram 不是替代 MoE，而是在同样的稀疏预算下，把"该查的"交给查表，把"该算的"留给注意力。**

```mermaid
flowchart LR
    subgraph 条件计算
        A[输入] --> B[Router 计算]
        B --> C[Top-k 专家]
        C --> D[加权输出]
    end
    subgraph 条件记忆
        E[输入] --> F[压缩+哈希算地址]
        F --> G[跨卡取一行]
        G --> H[门控写回]
    end
```

> 关键区别：条件计算的通信依赖 router 结果，无法提前发起；条件记忆的地址由哈希确定性给出，可以预取、用主干计算掩盖通信。

---

## 3. 最小链路：一次查表只做六件事

先不要看 kernel，先看主线：

```text
原始 token id
  → ① 压缩词表：把"写法不同、意思相同"的 token 并成一类
  → ② 收集 n-gram：取当前 token 和最近几个 token
  → ③ 哈希：把 n-gram 元组算成表行号
  → ④ 跨卡取行：从分片表里取回 embedding 行
  → ⑤ 融合投影：把取回的向量投成 hidden 增量
  → ⑥ 门控写回：决定信多少，写回 hidden states
```

```mermaid
flowchart TD
    T[原始 token id] --> S1[① 压缩词表\n同义写法并成一类]
    S1 --> S2[② 收集 n-gram\n取当前+最近若干 token]
    S2 --> S3[③ 哈希\nn-gram 元组 → 行号]
    S3 --> S4[④ 跨卡取行\n分片表 gather 一行]
    S4 --> S5[⑤ 融合投影\n向量 → hidden 增量]
    S5 --> S6[⑥ 门控写回\n决定信多少]
    S6 --> H[hidden states]
```

六个阶段里：

- **① 是准备**：让哈希输入更稳定。
- **②③ 是 Engram 独有的核心**：取 n-gram、算地址。
- **④ 是通信**：一张逻辑表拆到多张卡。
- **⑤⑥ 是把取回的东西安全折回主干**。

所以真正需要重点论证"为什么省不掉"的，是 **② 收集 n-gram** 和 **③ 哈希定位**。
但其他步骤也不是装饰，它们分别解决"记忆被劈裂""单卡放不下""查回来不一定有用"的问题。

---

## 4. 六步逐一拆：每一步为什么省不掉

### ① 压缩词表：先把"同义写法"并成一类

**它在做什么：**
对每个原始 token 做归一化：

```text
NFKC → NFD → 去重音 → 小写 → 空白压缩 → Strip
```

归一化后结果相同的 token 归为一个等价类，编号就是 `old2new`。压缩后词表 $V \le V_{old}$。

```mermaid
flowchart LR
    A["Apple"] --> N[归一化]
    B["apple"] --> N
    C["Apple "] --> N
    N --> O["等价类 id\n(old2new)"]
```

**为什么不能省：**
哈希的输入是 token 的**整数值**。
如果「Apple」「apple」「Apple 」是三个不同 id，它们会散到三个毫不相干的表行，同一个 n-gram 的记忆被劈成三份、互相稀释。

**不做会怎样：**
表容量被变体吃光，命中率下降，冲突率还会随词表变大而恶化。

**三个容易踩的细节：**

1. **纯空白 token** 在 Strip 前要换成私用区哨兵，再换回来。
   否则它会被抹成空串，大量 token 塌进"空串"这一类。

2. **非法 UTF-8 片段**用原始拼写作 key。
   否则字节级 token 全塌成替换字符。

3. **越界 id**（图像/视频占位）统一记为 `IMAGE_SENTINEL = -1`。
   这让"非文本不参与 n-gram 记忆"变成一次比较、一次选择。

---

### ② 收集 n-gram：把"回看窗口"从重算变成一次取

**它在做什么：**
对每个序列的每个 query 位置 $j$、每个回看阶 $r$，拼出元组：

$$
(t_{j-r},\dots,t_j)
$$

**为什么不能省：**
这一步决定 Engram 能不能在 decode 上跑得动。
decode 每步只新增一个 token。如果每次都重扫历史，代价是 $O(L\cdot n)$；但 n-gram 有**滚动结构**：

> 旧值乘 $m_1$ 加新 token，历史整体平移一阶。

于是代价可以做到 $O(1)$。

```mermaid
flowchart LR
    P["上一步窗口\n(t_{j-3}, t_{j-2}, t_{j-1})"] --> R[整体左移一阶]
    N["新 token t_j"] --> R
    R --> W["新窗口\n(t_{j-2}, t_{j-1}, t_j)"]
```

**不做会怎样：**
decode 每步开销随上下文长度线性增长，Engram 就退化成一个更贵的 attention。

**两源逻辑：kernel 复杂度的来源。**
当前步新算出的 token 叫 fresh，上一步已预测的 token 叫 prev，它们分属两块内存，靠 `remap[i] < 0` 分流；窗口跨不过去的历史部分从 `win` 取。
`cu_seqlens_q` 是 inclusive 前缀和，所以 `q_base = cu[i-1]`。

> 学习时先记住：**n-gram 不是每步重扫，而是滚动维护。**

---

### ③ 多项式滚动哈希：把 $O(V^n)$ 变成一张定长表

**它在做什么：**
用滚动哈希把 n-gram 元组算成行号：

$$
h_0 = 0,\qquad
h_r = \big(h_{r-1}\cdot m_r + t_{n-1-r}\big)\bmod p_{h,r}
$$

再经 `ngram_offsets` 加上该头的段首，得到最终表行号。

**为什么不能省：**
稠密枚举 $n$ 阶 n-gram 需要：

$$
\sum_{k=1}^{n}V^k
$$

行。
当 $V=10^5,\ n=4$ 时，约 $10^{20}$ 行、约 $2.3\times10^{12}$ GiB。
这不是"贵"，是**物理上不存在**。

所以哈希是唯一选项，而且必须接受"有损但可控"。

**三个设计各自守一条防线：**

| 设计 | 守什么防线 |
|---|---|
| **奇乘子** $m=2a+1$ | 偶乘子含因子 2，会让 $h\bmod 2$ 只取决于末位 token 的最低位；奇乘子与任意 $2^k$ 互素，低位也参与混合 |
| **bound = `(int64_max // V) // 2`** | 保证递推最大中间量 $h_{r-1}m_r+t_r < 2^{63}-1$，严格落在 int64 正数域。除以 2 不是保守，是必要：有符号溢出在 C++/Ascend 里可能未定义或静默截断，而乘子参与持久化权重寻址，错一位就是静默精度崩塌 |
| **模数跨层跨头全局互异** | 两同模同乘子会让多头退化成单头；同模不同乘子会让碰撞高度相关，并集去冲突失效。互异素数让各头碰撞近似独立，这是多头有效的统计前提 |

**冲突不消灭，用指数压制。**
单头单阶冲突率约：

$$
1-e^{-k^2/2P}
$$

$H$ 个独立素数下，同一 n-gram 在全部头同时撞上的概率约：

$$
(k/P)^H
$$

第二道防线是 ⑤⑥ 的门控：看到混叠噪声就把门关小。

```mermaid
flowchart TD
    G["n-gram 元组"] --> M1["头1: mod p1"]
    G --> M2["头2: mod p2"]
    G --> MH["头H: mod pH"]
    M1 --> O1["行号 + offset1"]
    M2 --> O2["行号 + offset2"]
    MH --> OH["行号 + offsetH"]
    O1 --> V[投票/门控\n碰撞需同时命中]
    O2 --> V
    OH --> V
```

> 最容易误解的点：**哈希不是精确记忆，它一定有冲突。Engram 靠"多头独立碰撞 + 门控"来容忍冲突。**

---

### ④ 分片表：一张逻辑表拆到多张卡

**它在做什么：**

```text
alignment   = lcm(256, engram_parallel_size)
padded_rows = ceil(num_embeddings / alignment) * alignment
num_per_part = padded_rows // engram_parallel_size
row_start    = rank * num_per_part
```

**为什么不能省：**
单层表约 120 万行 × 128 维：

- bf16 约 0.29 GiB；
- FP8 e4m3fn + ue8m0 块缩放约 0.15 GiB，省约 48%。

层数一多，单卡放不下，必须分。

**为什么取 `lcm(256, EP)`：**
这是两个要求挤进一个数：

- 256 对齐满足 gather kernel 的访存粒度；
- EP 整除保证各 rank 行段完全相等。

**为什么按行分，不按列分：**
hash 定位的是**行**，一次 gather 取一整行。
按列分会让一次查表要访问所有 rank，通信量乘 EP。

```mermaid
flowchart LR
    subgraph 逻辑表
        L["num_embeddings 行\n(按 lcm(256,EP) 对齐)"]
    end
    L --> R0["Rank0\nrow_start=0"]
    L --> R1["Rank1\nrow_start=num_per_part"]
    L --> RN["RankN\n..."]
    H["hash 行号"] -->|All-to-All 预取| R0
    H -->|All-to-All 预取| R1
    H -->|All-to-All 预取| RN
```

**为什么可以预取：**
地址由 hash 确定性给出，不依赖任何运行时计算结果。
所以 `EngramRuntime.fetch` 可以提前发起 All-to-All，用后面的 attention/FFN 计算把通信掩盖掉。
MoE 的 router 输出要算完才能发通信，做不到这一点。

```mermaid
sequenceDiagram
    participant D as Decode 步
    participant ER as EngramRuntime
    participant NET as All-to-All
    participant BK as 主干 (Attn/FFN)

    D->>ER: fetch(hashes)
    ER->>NET: 提前发起通信 (返回 hook)
    activate NET
    D->>BK: 继续算 attention / FFN
    BK-->>D: 计算完成 (通信被掩盖)
    NET-->>ER: 各行到齐
    deactivate NET
    D->>ER: hook() 取回本 rank 行
```

---

### ⑤ 融合投影：把查回的向量变成可用增量

**它在做什么：**
各阶查回的向量按头拼接 → `fused_kv_projection` 投到 `n_embed × (hc_mult+1)` → `unflatten`。
前 `hc_mult` 片对应 hidden，最后一片对应 embed。

**为什么要融合：**
`weight_hidden` / `weight_embed` 推理期不变，可以合成一个 `weight_fused` 一次、复用多次，省掉每次前向的两次小 GEMM 与一次中间张量。

**图像掩码：**
`images_seq_mask` 为真的位置跳过注入，保持原 hidden。
这和 ① 的 `-1` 哨兵是同一件事在两端的呼应：
**压缩端不让它进表，门控端不让它改隐藏态。**

---

### ⑥ 门控写回：查到了，不代表要用

**它在做什么：**
`engram_gate_fwd(..., inplace=True)` 做 RMSNorm 风格门控写回，原地更新 `hidden_states`。

**为什么不能省：**
查表结果**不保证有用**。哈希必然混叠，很多位置的 n-gram 也毫无信息量。
门控让网络自己决定"信多少"，这是 Engram 能容忍有损哈希的前提。

**没有门控会怎样：**
③ 省下的显存会以精度形式还回去。

**`inplace=True` 的取舍：**
省一份 `total_q × hc_mult × n_embed` 的显存；
风险是 hidden 被改写后反向不可复算，所以训练时需关掉。

> 学习时记住顺序：**先取后门。**
> 门控是最后一个环节，不是第一个；先取到了，才有"取到了但不用"的选择。

---

## 5. 一次推理实际怎么跑

### 5.1 prefill 和 decode 的差别

**prefill 与 decode 走完全相同的六个阶段，差别只在 ② 的输入规模。**

- **prefill**：一次处理整段 `total_q`，kernel 里 `max_seqlen_q` 大，两源几乎全走 fresh。
- **decode**：每步 `max_seqlen_q = nextn+1`（典型 1~6），走 prev 路径，靠 `win` 回看。

### 5.2 启动期：一次性

```text
CompressedVocabulary 构建 old2new（CPU，离线）
NgramHashMapping 生成 multipliers / vocab_sizes / offsets
EngramRuntime.preallocate → allocate：
  按首个 embedding 推 num_sf_packs、dtype、max_num_tokens
NgramEmbeddingParameters：
  分片 + 对齐 +（可选）FP8 缩放因子打包
EngramRuntime.initialize：
  权重写入 buffer → gather_sf → release_storage()
```

### 5.3 每步 decode：逐 token

```text
1. CompressedTokenizer.encode(ids)
   → compressed ids，图像/越界 → -1

2. gather_engram_tokens_zos
   → [1, max_ngram_size]（decode 时只有一个 query）

3. NgramHashMapping 取模 + offsets
   → table ids [1, H]

4. EngramRuntime.fetch(hashes)
   → 提前发起 All-to-All，返回 {layer_id: hook}
   ├─ 期间主干继续算 attention / FFN（通信被计算掩盖）
   └─ hook() 取回本 rank 拥有的行

5. fused_kv_projection → unflatten
   → [1, hc_mult+1, n_embed]

6. engram_gate_fwd(inplace=True)
   → hidden_states 原地更新

7. 进入下一层；图像位置跳过 6
```

```mermaid
flowchart TD
    A["CompressedTokenizer.encode\n图像/越界 → -1"] --> B["gather_engram_tokens_zos\n[1, max_ngram_size]"]
    B --> C["NgramHashMapping 取模+offsets\ntable ids [1,H]"]
    C --> D["EngramRuntime.fetch\n提前发起 All-to-All"]
    D -->|期间| E["主干算 attention/FFN\n通信被掩盖"]
    D --> F["hook 取回本 rank 行"]
    E --> G["fused_kv_projection → unflatten"]
    F --> G
    G --> H["engram_gate_fwd\ninplace 更新 hidden"]
    H --> I{"下一层?"}
    I -->|图像位置跳过门控| A
    I -->|继续| A
```

### 5.4 三个顺序要点

1. **④ 必须最早发起。**
   `fetch` 返回 hook 而不是直接返回结果，就是为了把通信发射点和消费点解耦。
   这是整个运行时生命周期 `preallocate → initialize → fetch` 存在的意义。

2. **`release_storage()` 在 `write` 之后。**
   大表写进 buffer 后，本地 CPU/临时存储立刻释放，常驻显存只有一份。

3. **门控是最后一个环节，不是第一个。**
   先取后门，才能"取到了但不用"。

```mermaid
stateDiagram-v2
    [*] --> preallocate
    preallocate --> initialize: 分配 buffer / dtype / sf_packs
    initialize --> fetch: 权重写入 + gather_sf + release_storage
    fetch --> fetch: 每步 decode 复用 hook
```

---

## 6. 进阶理解：Ascend kernel 为什么长成那样

第一遍学习可以跳过这一节；第二遍再看。

decode 的规模决定了优化方向：
`max_seqlen_q` 极小（≤6），序列数 `n_seq` 很大。
于是瓶颈不是算力，而是**访存粒度与调度**。

| | 朴素版 | 优化版 |
|---|---|---|
| 块粒度 | 1 block / 1 序列，32 线程 | 1 block / **BR=8** 序列 |
| 全局访存 | 每输出元素读一次 | 每输入元素**只读一次**（整行 token 驻留 UB） |
| 流水 | 无 | `num_stages=4` 预取 seqlens/remap/cu_seqlens |
| 调度 | 一次性 | `T.Persistent` 跨 block 循环，提升 L2 复用 |
| 图像哨兵 | `hit_image` | `hit`（`T.alloc_var`），跨阶传播 |

优化版分两阶段 SIMT：

1. **数据准备**：`win_ub` 回看窗口 + `tok_ub` 当前 token 行进驻 UB；
2. **计算输出**：从 UB 读、直写全局。

**为什么参数是 8 和 4：**

- **UB 不是瓶颈。**
  nextn=5、n=4 时 UB 峰值约 1.2 KiB，只占 192 KiB 的 0.6%；BR 调到 32 也才 2.4%。

- **BR 的天花板是线程数与尾块。**
  BR×64 ≤ 512 线程上限，且 `n_seq` 不能整除 BR 时尾块浪费。调大反而亏。

- **`win_ub` 的 stages 是 1、`sq_ub` 是 4。**
  窗口数据量大且每个 block 只用一次，开多份只是复制；标量元数据极小，开 4 份几乎免费却能盖住访存延迟。

```mermaid
flowchart LR
    subgraph 优化版两阶段SIMT
        P1[阶段1 数据准备\nwin_ub 回看窗口\ntok_ub token 行驻留 UB]
        P2[阶段2 计算输出\n从 UB 读 / 直写全局]
    end
    P1 --> P2
```

---

## 7. 四个不变量：改代码前先看

| 不变量 | 破了会怎样 |
|---|---|
| 乘子为奇数、`bound` 按式取 | int64 有符号溢出 → 静默错行、精度崩塌 |
| 素数跨层跨头全局唯一 | 多头退化为单头，或碰撞相关，门控压力剧增 |
| `seed + 10007×layer_id` 固定 | 表 ID 全变，训练/推理、GPU/NPU 之间不一致 |
| 压缩 pad 与 `-1` 哨兵分开 | 域外标记被当正常查表值，或反之 |

其中最危险的是：
**乘子参与持久化权重的寻址。**
任何一侧换了 tokenizer、seed 或编译期常量，症状都是**静默的错误结果**，不是报错。

---

## 8. 一张速查表

| 环节 | 输入 → 输出 | 省不掉的理由 |
|---|---|---|
| 压缩 | 原始 id → 等价类 id | 否则变体劈裂记忆 |
| 收集 | id → n-gram 元组 | 否则 decode 退化为 $O(L\cdot n)$ |
| 哈希 | 元组 → 行号 | 否则 $10^{20}$ 行、物理不存在 |
| 分片 | 逻辑表 → 本 rank 行段 | 否则单卡装不下、一次查表要问所有卡 |
| 门控 | 查回向量 → hidden 增量 | 否则混叠噪声直接污染主干 |

```mermaid
flowchart LR
    A[原始 id] -->|压缩| B[等价类 id]
    B -->|收集| C[n-gram 元组]
    C -->|哈希| D[行号]
    D -->|分片 gather| E[本 rank 行]
    E -->|门控| F[hidden 增量]
```
