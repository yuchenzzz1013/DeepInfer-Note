# DeepInfer 通信与 Buffer 源码阅读指南



## 1. 心智模型：字节如何移动，对象何时可复用

DeepInfer 的交互可拆分为五条路径；其中并非每条都是严格意义上的“通信域”，不应混成一条“请求流水线”：

| 交互路径 | 主要载体 | 传输内容 | 核心约束 |
|---|---|---|---|
| 进程内请求入口 | `Sequence`、调度队列 | token、采样参数、请求状态 | 入口不走网络 RPC，但控制对象仍可能经 SHM/ProcessGroup 广播 |
| CPU 控制面 | pickle + POSIX SHM SPMC ring | Python 控制对象 | rank0 单写；慢 reader 形成背压 |
| Host↔Device | pinned staging、批量 H2D、copy stream | metadata、input、部分输出 | 源对象保活；copy/compute stream 用 event 排序 |
| 模型数据面 | NCCL/HCCL、CP bucket、EP/SymmBuffer | KV、hidden states、expert token | session/handle 决定可访问与复用时机 |
| 权重重排 | IPC mirror、SHMEM/UDMA、P2P buffer | expert weight | 与每轮 token dispatch 是不同路径 |

理解任何 buffer，至少回答四个问题：

1. **Storage 是谁分配的？** 是 PyTorch tensor、mmap SHM、驱动 IPC 映射，还是 vendor 内部区域？
2. **谁可以看见它？** 同线程、跨流、同进程、跨进程，还是跨设备/主机？
3. **谁有权释放或复用它？** Python GC、session 退出、handle 完成、序列结束，还是显式 destroy？
4. **“零拷贝”指什么？** 是 view/别名、IPC 映射、远端直接读取，还是仅仅是异步 DMA？零拷贝不等于无同步。

```mermaid
flowchart LR
  API["离线 API<br/>add_request"] --> SEQ["Sequence"]
  SEQ --> SCH["C++ Scheduler"]
  SCH --> PIN["pinned host metadata"]
  PIN --> CS["copy stream"]
  CS --> DEV["device tensors"]
  DEV --> MODEL["模型执行"]
  MODEL --> CP["CP bucket"]
  MODEL --> EP["EP 或 SymmBuffer"]
  MODEL --> KV["KV 或 SWA 或 state"]
  CP --> OUT["采样与后处理"]
  EP --> OUT
  KV --> OUT
  OUT --> REL["DeferredRelease"]
  REL --> SCH

  CTRL["Python 控制对象"] --> PICKLE["8B length 加 pickle"]
  PICKLE --> SHM["SHM SPMC ring"]
  SHM --> WORKER["Worker ranks"]

  EPLB["EPLB 权重重排"] --> MIRROR["IPC 或 SHMEM mirror"]
  EPLB --> P2P["P2P recv buffer"]

  classDef buf fill:#eef7e6,stroke:#5f8f3e;
  class PIN,CS,DEV,CP,EP,KV,SHM,MIRROR,P2P buf;
```

## 2. 端到端：一次请求中的 buffer 流转

### 2.1 进入系统：不是网络请求，而是进程内 `Sequence`

`LLMEngine.add_request` 校验 token 并构造 `Sequence`，随后进入 scheduler 的等待队列。普通文本负载主要是 numpy token 数组与采样参数，不是 HTTP/gRPC 请求对象。

重点关注：

- `deepinfer/engine/llm_engine.py`：`add_request`、worker 管理、close 路径。
- scheduler 的 waiting/running/prefill 状态。
- `SequenceMetadata` 与源 `SequenceData` 的关系：示例已提示 metadata 内部可能保存裸指针，**Python 对象引用不被自动增加**。

### 2.2 调度输出：先写 pinned host，再进入设备

**ZOS** 在本文中只是源码里的路径标识，不擅自解释为某个英文缩写；具体模块与启用条件以当前代码为准。该路径会为 `input_ids`、`block_tables`、`cu_seqlens` 等分配 pinned tensor；sampler 输入也会放在 pinned host 区域。`copy_streams.cpp` 的策略可概括为：

- 连续输入通常保留源地址进入 H2D；能否直接用于异步 DMA 还取决于源内存是否可分页等条件。
- 非连续的小输入（阈值约 64 KiB）通常先拷贝到连续 pinned staging，再合并 H2D。
- 大 tensor 通常保留源地址进入批量 H2D 流程。
- 设备侧输出 storage 连续，子 tensor 通过 offset/view 表达。

**连续性比“是否 pinned”更接近分流条件；pinned 是异步 DMA 的内存前提，不应把“已 pinned”直接等同于“逐张量传输”。** 实际合并还受阈值、布局与批量策略影响。

### 2.3 执行阶段：计算流、通信流、拷贝流分离

CPU 不应成为每一步的同步屏障。流之间通过 event 连接：

- copy stream 完成后，计算流等待。
- CP 在独立 copy stream 中搬运 gathered 结果。
- EP `dispatch/combine` 返回 overlap handle；调用方以 `current_stream_wait()` 把依赖接回当前流。

异步只说明“提交不阻塞”，不说明“数据可立即复用”。

### 2.4 输出阶段：请求完成不等于所有内存立即可回收

`DeferredRelease` 会延后释放 metadata、output 及部分 pin 状态；clone 相关的 unpin 还要等对应 event。ZOS 场景下 CPU 可能已经排下一步，而 GPU 仍在执行上一步。

因此，看到内存暂时不下降时，先区分：在途请求、未完成 event、缓存块、延迟释放、真正的泄漏。

```mermaid
sequenceDiagram
  participant U as 调用方
  participant E as LLMEngine
  participant S as Scheduler
  participant H as Pinned Host
  participant C as Copy Stream
  participant G as Compute Stream
  participant M as CP 或 EP
  participant O as Output

  U->>E: add_request(tokens, params)
  E->>S: Sequence 入队
  S->>H: 写 metadata 或 block table
  H->>C: 小包合并或大包批量 H2D
  C-->>G: record event
  G->>M: all-gather 或 dispatch
  M-->>G: handle 或 event
  G->>O: sampling 加后处理
  O-->>E: RequestOutput
  Note over O,E: DeferredRelease 在后续同步点回收
```

## 3. Host↔Device：pinned、staging、view 与 IPC

### 3.1 pinned、pageable、staging 的区别

| 名称 | 位置 | 作用 | 特别注意 |
|---|---|---|---|
| pageable host memory | 普通主机内存 | 一般 CPU 数据 | 异步 H2D 可能退化为同步或隐式暂存 |
| pinned / page-locked | 锁页主机内存 | DMA 源/目标，支持异步传输 | 分配注册有开销，不能无限使用 |
| staging buffer | 临时 pinned 区域 | 聚合小张量、对齐、格式转换 | 多一次 memcpy，换更少更大的 DMA |
| device tensor | HBM/显存 | 模型计算与通信 | view 依赖父 storage 存活 |
| IPC mapping | 本进程映射的远端设备内存 | 跨进程共享 weight/activation | 映射不转移原 storage 所有权 |

对照 `try_concat` 阅读时，应按**连续性、尺寸、内存可分页性与批量条件**理解分流：**连续输入通常保留源地址；非连续小张量通常经 pinned staging 合并；大 tensor 通常保留源地址进入批量 H2D**。pinned 是异步 DMA 的前提，不是“逐张量传输”的充分条件。热路径偏好 pinned，也不意味着系统永久 pin 所有 host 内存。

### 3.2 view 与“零拷贝”的常见误解

以下都不是“完全没有任何拷贝”的同义词：

- `as_strided` / `narrow`：同一 storage 的不同视图。
- CP all-gather wait：结果可能直接 view bucket scratch。
- IPC import：远端设备 storage 在本进程的映射。
- KV share / block table：通过索引复用已有 block。

这些机制减少 payload 复制，但可能要求 session 保活、event 等待、IPC handle 维持，或父 storage 不提前释放。

### 3.3 IPC：传的是映射句柄，不是所有权

`CudaIPCWrapper` 要求 tensor 连续且 `storage_offset == 0`，导出 handle 及 shape/dtype；对端导入后构造同形 tensor view。CUDA 与 Ascend 的 API 名称不同，但生命周期原则一致：

- 导出方不能在导入方仍使用时释放或重构 storage。
- 导入方 close handle 只撤销本地映射，不释放原 tensor；close 前需确保本地 tensor view 不再被访问。
- EPLB 可以通过 `all_gather_object` 广播 handle，建立 per-rank peer mirror。

```mermaid
flowchart TB
  subgraph P0["导出进程 rank 0"]
    T["原 device tensor<br/>连续 storage"]
    H["export handle<br/>shape 与 dtype"]
    T --> H
  end

  subgraph P1["导入进程 rank 1"]
    M["open handle"]
    V["本地 tensor view"]
    M --> V
  end

  H -->|"broadcast handle"| M
  V -.->|"读取"| T
  C["close"] --> M
  N["close 不释放 T<br/>原 owner 仍负责 storage"]
  C --> N
  T --> N

  classDef owner fill:#fff0f0,stroke:#b44444;
  classDef view fill:#eef7ff,stroke:#3973ac;
  class T,H owner;
  class M,V view;
```

## 4. CPU 控制面：SHM ring 与 pickle 分帧

### 4.1 它不是通用多写多读队列

`ShmBroadcast` 的 ring 是 **SPMC：single writer, multiple readers**。约定：

- rank0 是唯一 writer。
- 每个 reader 有单调消费游标。
- 容量必须为 2 的幂；物理位置用累计字节数掩码得到。
- writer 用 release 语义发布；reader 用 acquire 语义读取。
- 跨主机时 SHM 不可见，回退到 `broadcast_object_list`；回退路径的同步与背压模型不同于 SHM ring，不应套用 SPMC、游标或自旋背压结论。

### 4.2 帧格式与背压

Python 层使用以下消息帧格式：

| 字段 | 长度 | 字节序 / 内容 | 作用 |
|---|---:|---|---|
| `length` | 8 B | little-endian | 标识后续 `pickle payload` 的字节数 |
| `pickle payload` | `length` B | pickle 序列化对象 | 承载实际 Python 控制对象 |

设缓冲区容量为 `C`、最慢 reader 已消费到 `slow`、writer 当前位置为 `w`、本次待发布字节为 `n`。若 `n` 包含帧头与 payload，则发布前需满足：

| 条件 | 含义 |
|---|---|
| `w - slow + n ≤ C` | 当前未消费数据与本次待发布数据之和不得超过容量 |
| `w - slow ≤ C` | 发布前已占用的未消费空间不得超过容量 |
| `n ≤ C` | 单个发布步骤不得超过容量 |

其中 `w - slow` 是由累计游标得到的逻辑占用量，实际物理位置通过掩码计算。`n` 的口径必须统一：若按线上帧长计算，应包含 **8 B length 头 + pickle payload**；若代码分段保留空间，则以对应 reserve/commit 口径为准。

ring 的可用空间由 writer 累计位置和**最慢 reader**的累计消费位置共同决定。空间不足时 writer 自旋；这不是消息丢失，也不是动态扩容。

实际实现还存在单次推进游标步长不超过 `C/2` 的限制，超长消息需分段发布。因此容量分析应同时考虑最慢 reader 滞后、完整帧尺寸和单次发布上限，不能只按“当前占用 ≤ C 且单条 ≤ C”判断。

### 4.3 名字生命周期与段生命周期不同

典型握手：

1. rank0 创建 `/deepinfer_bcst_...` 段。
2. 通过 ProcessGroup 广播段名。
3. barrier 等所有 reader attach。
4. rank0 尽早 `shm_unlink`。

`shm_unlink` 删除的是名称；已有 mmap 仍可用。底层映射在所有相关映射关闭或进程退出后失效，段存储则由内核在最后一个映射关闭且名称已解除链接后回收。源码同时明确：基线 spin 等待没有超时、取消或进程存活检测，reader 异常退出可能使 writer 永久自旋。

```mermaid
flowchart LR
  W["rank0 writer"] -->|"reserve 或 wait free"| RING[("SHM ring")]
  RING -->|"release publish"| R1["reader rank1"]
  RING -->|"release publish"| R2["reader rank2"]
  R1 -->|"consume cursor"| RING
  R2 -->|"consume cursor"| RING
  RING --> P["8B length 加 pickle"]
  P --> OBJ["反序列化对象"]
  N["capacity 是并发未消费字节<br/>最慢 reader 决定背压"]

  classDef ring fill:#f4f0ff,stroke:#7755aa;
  class RING,P,N ring;
```

## 5. 模型数据面：CP bucket、EP handle、SymmBuffer、Engram

### 5.1 CP：BucketBuffer + session 是“临时租约”

CP 的目标是让 all-gather、拷贝和计算重叠，而不是把 gathered KV 长期保留。

阅读 `parallel_utils/cp.py` 时抓住：

- `allocate_cp`：按每 rank payload、CP size、对齐尾空间、最大 session 数计算 bucket 容量。
- `cp_session`：进入 session 前等待前一次 side-stream copy；退出时等待输出 consumer，再清引用。
- `all_gather`：非连续输入会先复制进 bucket；连续输入才直接交给 `BucketBuffer.all_gather`。
- wait 返回的是带前缀维度的 view，随后 flatten。
- `copy_all_gather_result`：在独立 copy stream 中写入连续 out tensor，并返回 event。

关键结论：gathered tensor 别名 bucket storage，只应在 session 租约内使用。把 view 保存到下一次 session 后，就是 use-after-reuse 风险。

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> EnterSession: cp_session 进入
  EnterSession --> Launch: 等待上次 side copy
  Launch --> Wait: BucketBuffer.all_gather
  Wait --> Consume: 得到 gathered view
  Consume --> CopyOut: copy_all_gather_result
  CopyOut --> Exit: record event 或 consumer wait
  Exit --> Idle: 清引用且 bucket 可复用
  Consume --> Escape: 跨 session 保存 view
  Escape --> [*]: 数据可能被覆盖
```

### 5.2 EP：dispatch/combine 由 handle 串联，而不是“立即返回即完成”

`mlp.py` 中 MoE 通用路径使用 `EPBuffer`：

- `dispatch` 传入 hidden、topk、EPLB 统计、容量与对齐参数，返回 `EventOverlap`。
- `current_stream_wait()` 得到 dispatched hidden、topk weights 和 `EPHandle`。
- Grouped GEMM 使用 handle 中的每 expert token 数。
- `combine` 传入 MoE 输出、shared expert bias 和 handle，返回聚合结果。

源码中类似 `hidden_states.data = Tensor()` 的写法，是在将该 tensor 的 storage 引用替换为新对象以提前释放原引用；具体 API 与赋值形式以当前代码为准。它不代表通信完成，后续仍可能从 handle 读取计数。真正的复用契约由 DeepEP buffer 与 handle 决定。

### 5.3 SymmBuffer：固定规格 + 别名 + 融合 kernel

`use_mega_moe` 路径使用 `SymmBuffer`：

- backing storage 按固定规格缓存并复用；不能未经核对就断言所有权属于某个 tensor 对象。
- 相同规格的后续使用者可能取得缓存 view，复用条件与生命周期应以实际缓存实现为准。
- 构造后布局不变，依赖此稳定性做融合 kernel 的原地读写。
- norm/cast 输出可写入 `sym_buffer.x`、`x_sf`；gate 输出可写入 topk view。

这里要区分两层：

- DeepInfer 本仓库：调用参数、view 别名、共享与销毁顺序。
- vendor 实现：对称地址如何注册、内部队列、RDMA/传输细节。不能把后者脑补成前者。

### 5.4 Engram：专用查表缓冲，不是通用 KV Cache

`allocate_engram` 涉及 GPU bytes、RDMA storage bytes、QP 数/深度、atomic 限制等配置，可选 CPU RDMA storage。容量由层数、条目数、hidden、scale 等决定，所有权由全局 userbuffer 管理。

现有接口能证明“存在 RDMA 风格配置”，但不足以证明 DeepInfer 本仓库自己实现 QP/CQ/重传；这些属于 `EngramBuffer` vendor 边界。

## 6. 权重、激活、KV、SWA、workspace：不同容量系统

### 6.1 权重 buffer：最终大小与加载峰值不同

MoE 权重会从 HF layout 转成 runtime packed layout；FP4/FP8 还生成 scale。转换完成后，源码会主动将部分源 storage resize 为 0。Mega-MoE 还可能经过 DeepGEMM 转换和 clone。

因此，加载期 RSS/HBM 峰值可能高于最终权重体积。分析 OOM 要同时看源权重、目标权重、scale、中间转换结果，而不只计算参数文件大小。

### 6.2 激活与 workspace：没有统一 WorkspaceManager

- 普通路径使用 PyTorch 设备 tensor 存放 gate/up/down 的中间结果。
- Grouped GEMM 前后可能把部分 input storage 置空，以提前释放引用。
- Mega-MoE 直接把 norm/cast 结果写入 SymmBuffer。
- vendor kernel 的临时空间是黑盒，不应在 DeepInfer 本仓库中寻找一个统一 workspace 池。

### 6.3 KV、SWA、state 是不同对象

`KVCache` 至少包含：

| 成员 | 作用 | 组织方式 |
|---|---|---|
| `ca_cache` | compressed attention KV | block 寻址 |
| `ica_cache` | index attention KV | block 寻址 |
| `swa_cache` | 滑动窗口状态 | 每序列 ring slot |
| `ca_state` / `ica_state` | 压缩相关状态 | fp32 ring/state |

上表成员名用于帮助定位当前代码，重构时可能变化，以主分支实际定义为准。

注意：

- compressed/index KV 由 block table 寻址，`BlockManager` 负责 block 分配回收。
- SWA 不是无限 append cache，而是按序列与位置取模写入的定长 ring。
- state slot 与 KV block 是两套容量资源。
- clone/fork 期间通过 pin 防止 block 重用；clone event 完成后再 unpin。

```mermaid
flowchart TB
  SEQ["Sequence"] --> BT["block table"]
  BT --> CAB["compressed KV blocks"]
  BT --> ICB["index KV blocks"]
  SEQ --> SID["state_id"]
  SID --> SWA["SWA ring slot"]
  SID --> ST["compression state slot"]
  BM["BlockManager"] --> CAB
  BM --> ICB
  SM["state manager"] --> SWA
  SM --> ST
  PIN["pin_blocks"] --> CAB
  PIN --> ICB
  EVT["clone done event"] --> PIN

  classDef kv fill:#e8f4ff,stroke:#3973ac;
  classDef state fill:#fff4e5,stroke:#c77c11;
  class CAB,ICB,BT kv;
  class SWA,ST,SID state;
```

## 7. EPLB：权重迁移不是 token 路由

EPLB 有两层完全不同的事情：

1. **推理时路由**：gate 选择逻辑专家，EPLB map 把逻辑专家映射到物理 slot。
2. **重排时迁移**：按新旧映射复制权重，改变常驻权重布局。

`shuffle.py` 的路径可概括为：

- 同卡：copy/fill。
- 同节点 GPU：IPC peer mirror。
- Ascend：SHMEM/UDMA。
- 跨机或通用回退：临时 `recv_buffers` + `P2POp` + `batch_isend_irecv` + wait + copy 回权重。

“一层 mirror”是关键：mirror 逐层刷新复用，不是全模型持久副本；不能跨层持有旧 view。P2P 回退存在真实临时缓冲与二次写回，不能描述为全零拷贝。

```mermaid
flowchart LR
  OLD["旧 physical map"] --> PLAN["生成 copy、read、fill 计划"]
  NEW["新 logical 到 physical map"] --> PLAN
  PLAN --> LOCAL["卡内 copy 或 fill"]
  PLAN --> IPC["IPC peer mirror"]
  PLAN --> UDMA["SHMEM 或 UDMA"]
  PLAN --> P2P["临时 recv buffer"]
  P2P --> WAIT["wait 完成"]
  WAIT --> WRITE["copy 回 weight"]
  LOCAL --> DONE["新权重布局可用"]
  IPC --> DONE
  UDMA --> DONE
  WRITE --> DONE

  classDef path fill:#eef7e6,stroke:#5f8f3e;
  class LOCAL,IPC,UDMA,P2P path;
```

## 8. 易混淆名称与术语

- **Buffer**：有 storage、可见范围、所有权与回收规则的字节或张量区域；不一定是可排队消息。
- **Pinned memory**：受锁页限制、可用于设备 DMA 的主机内存；注册成本较高。
- **Staging buffer**：用于聚合、对齐、格式转换的临时中转 buffer。
- **IPC handle**：设备内存跨进程映射句柄；映射不等于所有权转移。
- **SPMC**：单生产者、多消费者；本仓库 SHM ring 中 rank0 固定为 writer。
- **Acquire / release**：跨线程或进程的可见性顺序语义。
- **BucketBuffer / session**：文档中 CP 使用的 bucket/session 抽象；底层可能属于 vendor/DeepEP 边界。`session` 不是性能建议，而是 view 的租期。
- **EPHandle**：后续 combine 所需的 handle/元数据；handle 不一定拥有数据。
- **EventOverlap**：通信与计算重叠的返回对象；event 表达设备执行顺序，不自动表达 Python 业务对象所有权。
- **SymmBuffer**：融合路径使用的对称中间 buffer；内部布局属于 vendor 边界。
- **KV Cache**：这里特指 compressed/index attention KV；`KVCache` 对象还包含 SWA/state 等状态。
- **SWA ring**：按序列和位置取模写入的滑动窗口状态。
- **Workspace**：kernel 或库的临时存储；DeepInfer 本仓库没有统一 WorkspaceManager。
- **Backpressure**：下游未消费导致上游等待；SHM 体现为游标背压，KV 体现为调度准入。
- **Zero-copy**：通过 view、映射或远端读写减少 payload 复制；不代表无通信或无同步。
- **Rendezvous**：建立分布式通信组的地址交换；`tcp://` init 不代表推理数据走 TCP。
- **mirror**：可能是逐层复用的映射，不是完整权重副本。
- **block table**：复用的是 block，不代表 tensor storage 可立即归还给驱动。
