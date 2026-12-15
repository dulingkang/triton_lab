# triton_lab

Triton kernel 的**判据实验集**：tile / mask / 融合收益各自成立的前提条件是什么，以及前提不成立时会发生什么。
从私有主仓 LxCC 的 `labs/triton_lab/` 摘出为独立公开仓，两边同源。

**不是** LxCC 的 GPU Backend，也不是类脑部署运行时——它是旁路练习。

## 边界（面试必说）

1. 目的：补 **tile / mask / 融合收益的前提判据**，不是"会写 kernel"。
2. 不是：LxCC Backend、bid/SNN 部署主路径。
3. 迁移：同一套铺砖直觉 → 板端算子库 / 指令映射。
4. 主故事仍在主仓：图 IR、ABI、edge DMA、golden。
5. 文中 `lx/…`、`bid_toolkit/…`、`doc/study/…` 都是**私有主仓**内的路径，在本仓打不开。
   保留行号锚点是为了我能回溯每条断言的出处，不是为了让你点开。

## 环境

左列已实测；**右列未核实**——此前这里写过 "RTX PRO 6000 Blackwell · 188 SM · 95 GB · sm_120 · CUDA 13.2"
并引用 `factory rtx-workstation-runbook.md`，但那份 runbook 在五个仓里**都不存在**，规格也无任何实测或文档支撑，
故整列撤销、只留待确认清单。

| | 本机小卡（已实测） | 远端大卡（未核实） |
|---|---|---|
| GPU | RTX 4060 Laptop · 24 SM · **L2 32 MB** · 8 GB · sm_89 | 待确认型号/显存/架构 |
| 栈 | torch 2.10.0+cu128 · triton 3.6.0 · driver 616.56 | 待确认三件事：torch 版本、triton 装没装、ptxas 认不认该架构的 target |
| 用途 | **机制课**：秒级反馈、L2/roofline、测时口径 | 计划：解除 8 GB 截断 + 给闭式倍数做独立反向检验（**尚无一行代码**） |
| 注意 | DVFS/热节流：跨 run 抖动 14–30% → 必须多组取中位 | 仓内无访问通道（另一仓的 `scripts/` 里只有**嵌入式加速板**的 ssh/telnet，不是这张大卡的通道）；**先验 triton 能跑通再规划** |

triton 侧的兼容性风险**已排除**，不必远端试错：3.6.0 的 `backends/nvidia/compiler.py` 用
`sm_arch_from_capability()` 按设备 capability 推导 target（无硬编码白名单），且 `compiler.py:35`
有 `arch >= 100` 的 Blackwell 分支。真正的未知数只在远端那台机的 torch/CUDA/driver 组合。

分工原则：**小卡学机制，大卡出数字**。只用大卡 → 反馈稀疏学不牢；只用小卡 → 8 GB 装不下真实 workload，数字没说服力。

但**当前最值钱的缺口不在大卡**：causal mask、变长 packing、`M=G` 的 GQA-decode kernel 这些是"换 kernel 写法"
而不是"换更多显存"，本机小 N 就能写（decode/KV-cache 与 GQA 本身已在 03 做完）。
大卡只能补两样本机结构性做不到的事（见 `results.md` 末节）。

## 进度

| 文件 | 状态 | 说明 |
|------|------|------|
| `01_l2_roofline.py` | ✅ 本机跑通，自检全 PASS | 扫工作集 + host/GPU 开销分解 + 自动校验 5/3 预测 |
| `02_attention_tiled.py` | ✅ 本机跑通，rc=0，三层对拍全 ok | naive 三 kernel（物化 `S`）vs flash 在线 softmax + roofline 标定 + 峰值显存实测 + 闭式倍数校验 |
| `03_attention_decode.py` | ✅ 本机跑通，rc=0；四次独立运行，**真翻两条 + 压线一条** | decode/KV-cache：fused / split-K(flash-decode) / naive 三写法 + GQA + **L2 驻留判据** + copy/纯读双天花板标定（P6 靠新立的纯读口径才成立）。翻掉的是 P4b（GQA 省显存不省时间）与 P3（`B·H ≥ SM` 只是代理，GQA 组反例）；P2 在 `--heads 8` 下 +23%～+25% 压容差线，判定跨 run 不稳 |
| `04_matmul.py` | ✅ 本机跑通，rc=0；两轮独立运行，**真翻两条 + 口径错四次** | matmul 铺砖三边分工 + persistent vs grid + `num_stages` 自我证伪 + SMEM 编译期墙。翻掉的是 `TILING.md` §4.3 第 1、3 条：persistent 的差异来自 **occupancy** 不是尾块不均（尾块时间上界只有 6.2%）；"K 方向决定重读次数"**跑前就被流量式子否证**（式子里没有 BK）。正确表述：**BM/BN 决定流量与并行度，BK 决定 SMEM 与流水深度** |
| `05_upstream_4541.py` | ✅ 本机跑通，rc=0；3.6.0/3.7.0/3.8.0 三档自检全一致 | **不是 roofline lab，是上游缺陷复现**：triton#4541（tutorial 的反向忽略 `causal`）。3.6.0 复现出非因果反向 dq/dk/dv 错 **93–103%**，3.7.0/3.8.0 已修（#8565）；两个独立参考互证排除精度解释。对外已发一条 triage 评论（**不是 PR**） |
| `results.md` | ✅ | 01/02/03/04 多次独立运行数据、结论、被推翻的预测、方法论修正、大卡待复测项，**加 §05 上游对照**（#4541 的复现、修复归因、sha256 锚版本、已发布评论与口径纪律） |
| `TILING.md` | ✅ | 判据顺序六步 + 与 L3/L1 的七条同构映射 + 边界口径（§2 第⑥步、§4.2 都是 03 换来的；§4.3 的跑后对账是 04 换来的） |

02 拿到的最有价值的一条不是"flash 快 4 倍"，而是**加速比有闭式上限**：

```
稳态倍数 = 屋脊点 / naive算强度 = ridge / (2D/5)
```

跨 head_dim 32/64/128 预测 9.14 / 3.99 / 2.03×，实测 7.77 / 4.00 / 1.86×；N=8192 时 naive 光放
`S`+`P` 就要 8.00 GB 直接 OOM，flash 峰值 0.031 GB（差 257×）——**长序列上 naive 是先跑不了，不是先变慢**。
另外我押的"倍数随 N 一直涨"和"用结构 AI 对屋脊点判 regime"**两条都被推翻**，原样留在 `results.md`。

03 是把上面这条结论**推到它不成立的地方**：decode 形态下 flash 消除的中间量从 `Θ(N²)` 掉到 `Θ(L)`，
于是同一份在线 softmax 只值 **1.09×**（闭式 `1+4G/D` = 1.062，偏差 3%）。⇒ 判据合并成一条：

```
大倍数 ⟺ AI_naive < 屋脊点 < AI_fused      （tiling 必须能改变 regime 才放大）
```

而 decode 的算强度 **恒等于 GQA 组数 G**（与 L、D 无关），MHA 就是 1 FLOP/byte →
算力上限只有峰值的 **1.1%**，我实测 1.09% 正落在上界。两条押注被真推翻，都留着：
**GQA 省显存不省时间**（唯一字节降 8×、时间只降 23%，因为请求量与 G 无关）、
**split-K 的收益不取决于填充度而取决于带宽饱和度**（`B·H=5.3×SM` 时仍有 1.17–1.29×，我把代理变量当成了原因）。
而 **P2 那条是"压容差线"而不是翻车**：`1+4G/D` 在贴线组只差 +3%，但 `--heads 8` 那轮差 **+23%～+25%**，
两次运行一次判 ✓ 一次判 ✗ —— 偏差机制查清了（naive 有 3 个 kernel，低并行时比 fused 更早发不满请求），
但**判定本身不稳，所以两边都不记**。

04 把问题换成 **matmul 的铺砖三边各自决定什么**，结论跟 `TILING.md` §4.3 原来押的**相反**：

```
BM/BN  →  决定结构流量（A 重读 ⌈N/BN⌉ 次、B 重读 ⌈M/BM⌉ 次）与并行度（⌈M/BM⌉·⌈N/BN⌉）
BK     →  只决定 SMEM 占用与流水段数，对流量与并行度毫无影响
```

"K 方向决定重读次数"这条**不需要跑就能查出来是错的** —— 流量式子里根本没有 BK。
实测佐证：tile 面积 ×4（32×32→128×128）使结构流量 **÷4**，时间只 **÷1.48**，
因为省下来的重读大部分本来就没走 HBM。由此引出一条比结论更值钱的**口径纪律**：

```
结构流量 = A·⌈N/BN⌉ + B·⌈M/BM⌉ + C   ← 上界：假设重读全打 HBM（本机实测 ÷copy = 275–406%）
唯一足迹 = A + B + C                  ← 下界：每个元素至少搬一次（本机实测 ÷copy = 6–37%）
```

两个数差**一个数量级**，差别全在"L2 承接了多少重读"。⇒ **matmul 的 roofline 对账必须同时报上下界，
只报一个口径就是在讲故事**。我第一版只报了上界，后果不是数字难看，而是**贴线门永久虚假满足**
（分子永远 > 分母），四条押注"全部过门"却一个都没判成 —— 这条写进 `results.md` §04 方法论修正①。

> **计划改过，原因记在这**：原清单是「`01_vector_add` 从 doc `04b` 迁入、`02` 从 `04c` 迁入」，
> 那是**抄 tutorial，零独立发现**。改成先做 L2/roofline 判据实验——因为它产出了一个
> 连 `04c` 自己都解释错了的结果（详见 `results.md` 与 `TILING.md` §2）。
> `04b / 04c` 仍留在 `doc/study/compile/code/` 作入门；`04c` 的误导结论已在 2026-12-12 修掉，
> 现在它会在前提不成立时自己报警。

## 复现

```bash
cd triton_lab    # 本仓根目录（在主仓里则是 cd labs/triton_lab）
python3 01_l2_roofline.py                                    # 默认 --sizes 20 21 23 25 26
python3 01_l2_roofline.py --sizes 20 23 25 27 28 --block 2048 # 显存更大的机器用（远端待核实）
python3 01_l2_roofline.py --no-launch-probe                  # 跳过 CUDA graph 开销分解

python3 02_attention_tiled.py                                # 默认 N=256..8192，naive 会在 8192 OOM
python3 02_attention_tiled.py --dim 32 --sizes 1024 2048 4096 # 验闭式倍数 ∝ 1/D
python3 02_attention_tiled.py --dim 128 --block 128 --warps 8 # 撞每 SM 99 KB 片上共享内存上限
python3 02_attention_tiled.py --heads 8                      # 显存紧或多卡时用
python3 02_attention_tiled.py --sdpa-bench                   # 加 PyTorch 官方 SDPA 作工业基线

python3 03_attention_decode.py --sdpa-bench                  # 默认 B=4 H=32 D=64，L 扫 4k/16k/64k
python3 03_attention_decode.py --groups 8 --sdpa-bench       # GQA：AI 应 ×8（而时间几乎不变，见 03 结论）
python3 03_attention_decode.py --heads 8 --splits 1 2 4 8 16 # 扫 NS，验 split-K 的判据
python3 03_attention_decode.py --dim 32                      # 验"时间 ∝ D"

python3 04_matmul.py                                         # 默认 base=4096（唯一足迹 6N²=100 MB，才装不进 L2）
python3 04_matmul.py --warps 4                               # 固定 warps → 贴线区里才有同 warps 的一对，P5 才可判
python3 04_matmul.py --probes p3                             # P3/P5 两臂：BK 16→128（流量与并行度都不变）与 BM/BN 32→256（结构流量 ∝ 1/边长 → ÷8，但时间反而变慢）
python3 04_matmul.py --probes p6                             # SMEM 编译期墙（只编译不计时）
python3 04_matmul.py --no-cublas                             # 跳过 cuBLAS 基线（vs cuBLAS 与算力份额列变 "-"）

# 05 不是 roofline lab，是上游缺陷复现：要先取一份对应 release 的 tutorial（不入库）
curl -sO https://raw.githubusercontent.com/triton-lang/triton/v3.6.0/python/tutorials/06-fused-attention.py
python3 05_upstream_4541.py --tutorial ./06-fused-attention.py  # 3.6.0：期望 causal=False FAIL，自检一致
```

无卡环境：五个脚本都打印提示并返回 0（不是脚本坏了）；`05` 另外还需要先 curl 一份上游 tutorial。可先读 `TILING.md`。
`02` 的两类"跑不了"是分开的：**显存 OOM**（naive 的 `S`+`P`，属预期结论）与
**片上 SMEM OutOfResources**（tile × head_dim 编译期就被拒，属物理墙），报错文本不同。

## 还缺什么（按价值排序，前四项**都不需要大卡**）

| 缺口 | 要大卡吗 | 说明 |
|---|---|---|
| **GQA decode 的 `M=G` kernel** | 否 | 03 的 P4b 被推翻后唯一的直接产出：整组 G 个 query 头塞进**同一个 program**，让一份 K/V tile 服务 G 次 QKᵀ。附带的好处比省时间更关键——`M>1` 才能用 `tl.dot`，decode 这才吃得上 tensor core（现在 `M=1` 只能逐元素乘加，这正是官方 SDPA 在 G=8 上比我快 57% 的地方） |
| **02 的口径复核** | 部分 | 03 测出**纯读上限比 copy 上限高 11%**（249 vs 225 GB/s），于是 02 里 137–189% 的表观带宽**至少有一部分是分母错**，不是全被 L2 吸收。本机可重测口径、但**拆不开两个归因**（L2 只有 32 MB）→ 已在 `results.md` §02 降级为**待复核**，别再当结论引用 |
| causal mask / 变长 packing | 否 | 03 已经做了 GQA 与 split-K，剩下这两个仍是 kernel 写法问题，本机小 L 可验。变长（`cu_seqlens`）尤其值得做：它是"mask 挡尾块"那条判据的真实版本 |
| **split-K matmul**（`M/N` 小而 `K` 大的形态） | 否 | 04 跑前裁掉了它（怕原子写/部分和回写污染 P3 的流量对账），于是"BK 决定流水深度"这条只在 `M=N=K=4096` 方阵上验过。它同时是 04 与 03 的接缝：decode 的 `M=1` 形态就是 split-K 的主场 |
| **编译器发射 Triton 的桥** | 否 | 这才是"串起来"的正题：`annotate_matmul_tile`（`lx/compiler/passes.py:57`，`lower.py:88` 消费成 tile attrs）已存在，但**没有任何 lab 演示 kernel 被编译器吐出来**。目前 01/02/03/04 全是手写，与 LxCC 是两条平行线 |
| W8A8 / 量化路径 | 也许 | 此前 README 承诺"大卡出 W8A8 数字"，实际**一行代码都没有**，已撤销该承诺 |
| 远端重跑 01/02/03/04 | 是 | 排最后：只加数字可信度，不加机制理解；且前置条件是访问方式，不是脚本。04 尤其需要：本机屋脊点 139.1 会漂，`AI_唯一 = 1365 ≫ 屋脊点` 机器无关，但"达到算力线的比例"（62.8–92.1%）一定变 |

> **原来的第一行「decode / KV-cache 形态的 attention —— 最大的洞」已经补上**（`03_attention_decode.py`：
> canonical 组只翻 P4b，`--groups 8` 再翻 P3，`--heads 8` 那轮把 P2 顶到容差线上，见 `results.md` §03）。
> 这一轮真正留下的缺口是**被推翻的那两条**，不是原来列的那些。

> **`04_matmul.py` 那一行也已补上**（押注 P1–P4 抄自 `TILING.md` §4.3、P5–P6 写脚本时新加，
> 全部跑前落地；两轮独立运行 rc=0，见 `results.md` §04）。它留下的缺口不是原来列的那些，
> 而是**四条押注被推翻或判不出**：P1（尾块时间上界只有 6.2%，压在 3% 容差线上，押注本身没判别力）、
> P3（"K 决定重读次数"跑前就被流量式子否证）、P5（只在 `--warps 4` 那轮判出，默认轮贴线区卡在 warps 边界）、
> 以及 P6 只是**保守上界**（Triton 实际 Required 比模型小一档）。

执行路线：`doc/study/ob/06_SOP_Playbooks/compiler/优先执行路线_深入Triton与交付.md`（私有仓，§1.7 是本仓公开与 PR 的前置条件）
对外口径：`doc/study/compile/site/compare.html` §5（P0 缺口 = 算子级 codegen）（私有仓，随站点上线后可公开访问）
