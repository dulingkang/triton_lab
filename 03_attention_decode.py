#!/usr/bin/env python3
"""Triton lab 03 — decode attention：把 02 的结论推到它的边界上去打破。

02 拿到 flash 比 naive 快 **4.00×**。但那个倍数是怎么来的？02 里 naive 的中间量是
`S = QKᵀ`，规模 **Θ(N²)**；flash 的收益本质是"把一次 N² 物化从 HBM 上抹掉"。

decode（自回归推理每一步只出 1 个新 token、KV 走 cache）形态下，同样的技巧
中间量只有 **Θ(L)** —— 物化量掉了两个数量级。所以本脚本要测的是：

    **tiling / 融合的大倍数，是否只在"它能改变 regime"时才存在？**

三种写法，同一份数学（都是 softmax(qKᵀ)V，FLOPs 恒等）：

  fused = 每个 (b,h) 一个 program，沿 L 滚动在线 softmax，S/P 只在寄存器  ← flash 的 decode 形态
  split = 把 L 切成 NS 段并行跑，再用 combine 归并 (m,l,acc)             ← flash-decode
  naive = qKᵀ 物化 S(fp32) → 两趟 softmax 物化 P(fp16) → PV              ← 与 02 同构

第一性原理模型（fp16 存储，B=batch、H=query 头、G=GQA 组数、Hkv=H/G、L=cache、D=head_dim）：

    FLOPs     = 4·B·H·L·D                       ← QK 2 + PV 2，三种写法**完全相同**
    KV 字节   = 4·B·Hkv·L·D                     ← 唯一的大头，且**每个元素只被用一次**
    fused/split = KV + 4·B·H·D                  ← Q 读 + O 写，可忽略
    naive       = KV + 4·B·H·D + 16·B·H·L       ← S 写4+读8(两趟) + P 写2+读2

⇒ 算强度（这是本脚本的全部要害）：

    AI_fused = 4·B·H·L·D / (4·B·Hkv·L·D) = **G**        ← 与 L、D 都无关！
    AI_naive = G / (1 + 4G/D)

也就是：

  * **MHA 的 decode，AI 恒等于 1 FLOP/byte。** 本机屋脊点 ≈101 → 达成算力只能是峰值的 ~1%。
  * **GQA 不是"省显存"，它把 roofline 横坐标乘 G 倍。** 但要 G ≥ 101 才够到屋脊点 ——
    现实 G≤8，所以 **decode 永远是 memory-bound，任何 kernel 写法都改不了这件事**。

跑前押的结论（先写死，不许看完再编）：

  P1  fused / split 的表观带宽都应贴带宽线（80–100%），算力份额只有 ~G/101。
  P2 **naive/fused 倍数 ≈ 1 + 4G/D**：MHA、D=64 → **约 1.06×**，而不是 02 的 4.00×。
     这条是对 02 结论适用边界的证伪式检验：02 的 4× 全部来自被消除的 **N²** 物化。
  P3 split-K 的收益只取决于 B·H 是否填满机器，**与 L 无关**；
     B·H ≥ ~2×SM 时收益 ≈ 0 甚至为负（多一次 launch + partial 流量），
     B·H ≤ SM 时收益 ≈ min(NS, SM/(B·H))。
  P4 固定 L/B/H/G，时间 ∝ D（带宽受限的签名，compute-bound 时应该与 D 无关）；
     固定其他，时间 ∝ 1/G（KV 字节 ∝ 1/G）。
  P5 decode 的 naive **不会 OOM**（显存 Θ(B·H·L) 线性），与 02 的 Θ(T·N²) 悬崖对照。
  P6 附带自检：02 里我见过表观带宽 157–179% 的失真，成因是"结构流量含被 L2 吸收的重读项"。
     decode **没有任何重复读**（每个 KV 元素只用一次）→ 本脚本的表观带宽必须 **≤100%**。
     若也出现 >100%，说明 P6 的归因是错的，02 那条诊断要跟着返工。

统一规则（02 + 03 合起来才看得出来，跑前押）：

    大倍数 ⟺ AI_naive < 屋脊点 < AI_fused      （tiling 改变了 regime）
    02：AI_naive=2D/5≈25.6 < 101.5 < AI_fused（实测已顶算力线） → 4.00× ✓
    03：AI_naive≈1.0  < AI_fused=1.0 ≪ 101.5 → 不改 regime → 押倍数退化成纯流量比 1.06×

Run:
    python 03_attention_decode.py
    python 03_attention_decode.py --heads 8 --splits 1 2 4 8 16   # 逼出 split 的收益（P3）
    python 03_attention_decode.py --groups 8                      # GQA：AI 应乘 8（P4b）
    python 03_attention_decode.py --dim 32                        # 时间应随 D 线性变（P4）
    python 03_attention_decode.py --lens 1024 4096 16384 65536    # L 很大时 naive 也不 OOM（P5）
    python 03_attention_decode.py --sdpa-bench                    # 官方实现作工业基线

跑后补注（**与上面的押注分开记，不改写原文**）：

  P6 原文押"表观带宽必须 ≤100%"，首跑 fused 报 110–111% → 按字面是被推翻。但那个
  分母是 **copy 天花板 = R+W 混合口径**（一半带宽预算花在写上），而 decode 几乎是
  纯读，所以 >100% 可能只是尺子用错了，不是流量模型漏算了字节。脚本因此加测
  calibrate_read()（纯读上限）作为第二把尺子，P6 改用它判定。
  ⇒ 这条反过来影响 02：02 里 157–179% 的失真，我当时**全部**归因给"重读被 L2 吸收"，
     没有排除"分母口径错"这个竞争解释。02 的那条诊断**待复核**，不能继续当结论引用。

  另：首跑 P3/P4/P4b 集体"被推翻"是**实验装置错**，不是物理错 —— L=512/2048、
  B·H=4~8 时 KV 工作集只有 0.004–0.03 MB，整份落在 32 MB L2 里，0.045 ms 基本是
  launch 开销，roofline 的带宽线根本不适用。已内建 resident 判据（row_for 的
  l2_bytes 参数 + 表格"驻留?"列，押注只对非驻留行对账）+ pick_L() 自动把探针 L
  放大到 KV ≥ 4×L2。这是本脚本最容易踩的坑：**decode 的 case 天然就小**。

  P4 的"D 探针"还暴露了第二层装置问题，和上面那条不同源、更值得记：探针是 batch=1，
  所以它的 program 数 = --heads。`--heads 8` 那轮只跑到纯读上限的 ~33%，此时
  时间由并行度而非带宽决定，"∝D"当然不成立 —— 但这**不能记成押注被推翻**，因为
  P4 押的原文自带"带宽受限的签名"这个前提，前提没进到就等于没测。所以 P4 现在
  按贴线与否分三态输出（成立 / 被推翻 / 不可判定）。⇒ 与 P3 那条是同一个教训的
  两个方向：**判据要押机制量（贴没贴线），不能只押代理量（填充度、工作集大小）**。

  P2 也记一笔：`--heads 8` 那轮倍数 1.30–1.33× vs 预测 1.06×，偏差 **+22%～+25%，正好压在 25% 容差线上**，
  四次 run 里 ✓ / ✗ 各半。所以它**既不算推翻也不算成立**，只记"判定不稳"。机制是清楚的：贴线的是 fused，
  掉线的是 naive（3 个 kernel、两段串行往返，program 少时先发不满访存请求）⇒ `1+4G/D` 是
  "两条路径都贴线时"的流量比。⚠ 但它跟 P4 的处理**故意不同**：P4 原文自带"带宽受限的签名"这个前提，
  所以配得上一个三态门；P2 原文什么前提都没写，那就只补注机制、**不回头给它补门** ——
  门必须事先立，不能看完数据再补，否则整套押注对账就退化成了挑数字。
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys

FP16_BYTES = 2


def _require_cuda() -> bool:
    import torch

    if not torch.cuda.is_available():
        print("无 CUDA：跳过（不是脚本坏了）。")
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        print("未安装 triton。")
        return False
    return True


def bench(fn, warmup: int = 3, iters: int = 20, groups: int = 3, pick: str = "median") -> float:
    """workload 计时用 median（抗抖），天花板标定用 max（"上限"就该是能达到的最好值）。"""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    res = []
    for _ in range(groups):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        res.append(s.elapsed_time(e) / iters)
    return min(res) if pick == "max" else statistics.median(res)


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------- 天花板标定

def calibrate(copy_mb: float, gemm_n: int) -> tuple[float, float]:
    """返回 (fp16 GEMM 实测 TFLOPS, 实测 DRAM 带宽 GB/s)。与 02 同口径。"""
    import torch

    a = torch.randn(gemm_n, gemm_n, device="cuda", dtype=torch.float16)
    b = torch.randn(gemm_n, gemm_n, device="cuda", dtype=torch.float16)
    ms = bench(lambda: a @ b, warmup=5, iters=10)
    tflops = (2 * gemm_n**3) / (ms / 1e3) / 1e12

    n = int(copy_mb * 1024 * 1024 / 4)
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    cms = bench(lambda: y.copy_(x), warmup=5, iters=10)
    bw = (2 * n * 4) / (cms / 1e3) / 1e9
    del a, b, x, y
    torch.cuda.empty_cache()
    return tflops, bw


def calibrate_read(mb: float, sm: int, warps: int) -> float:
    """纯读带宽上限（GB/s）。与 copy 天花板分开测，是 P6 能否定论的前提。

    copy 口径是 **R+W 混合**：一半带宽预算花在写上，拿它当"读"的上限会系统性
    低估。而 decode fused 几乎是纯读（写只有 B·H·D 那点 O），所以它的表观带宽
    可以**合法地**超过 copy 天花板。第一版 P6 报出 111% 就是这个原因，而不是
    物理破了、也不是 02 的归因错了。要区分这几种解释，只能把纯读上限单独测出来。

    单配置标定很抖（同一台机器跑出 247/248/249，也跑出过 216 —— 比 copy 还低）。
    而"上限"该取**能达到的最好值**而不是中位数，所以扫几个 (nprog, BLOCK) 取 max。
    调用方另外必须检查它 ≥ copy：纯读不可能比 R+W 混合还慢，若测出来更低，
    说明这把尺子本身失效，此时 P6 只能判"不可判定"，不能判"押注被推翻"。
    """
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _rd(X, OUT, per, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        acc = 0.0
        base = pid * per
        for off in range(0, per, BLOCK):
            acc += tl.sum(tl.load(X + base + off + tl.arange(0, BLOCK)).to(tl.float32), 0)
        tl.store(OUT + pid, acc)

    best = 0.0
    for nprog in (8 * sm, 24 * sm):
        for blk in (1024, 2048, 4096):
            per = int(mb * 1024 * 1024 / 2 / nprog) // blk * blk   # fp16，与 K/V 同 dtype
            if per < blk:
                continue
            x = torch.randn(per * nprog, device="cuda", dtype=torch.float16)
            o = torch.empty(nprog, device="cuda", dtype=torch.float32)
            ms = bench(lambda: _rd[(nprog,)](x, o, per, blk, num_warps=warps),
                       warmup=3, iters=8, pick="max")
            best = max(best, (per * nprog * 2) / (ms / 1e3) / 1e9)
            del x, o
            torch.cuda.empty_cache()
    return best


# ---------------------------------------------------------------- 流量模型

def model(B: int, H: int, G: int, L: int, D: int) -> dict:
    """按上面的第一性原理式子算三种写法的 FLOPs / 字节 / 算强度。"""
    Hkv = max(H // G, 1)
    flops = 4.0 * B * H * L * D
    kv = 4.0 * B * Hkv * L * D                  # K 与 V 各 2 字节
    qo = 4.0 * B * H * D                         # Q 读 + O 写
    sp = 16.0 * B * H * L                        # S: W4 + R8（两趟 softmax）；P: W2 + R2
    fused = kv + qo
    naive = fused + sp
    return {
        "Hkv": Hkv,
        "flops": flops,
        "fused_bytes": fused,
        "naive_bytes": naive,
        "kv_bytes": kv,
        "sp_bytes": sp,
        "ai_fused": flops / fused,
        "ai_naive": flops / naive,
        # P2 的核心：倍数只该是流量比，因为两种写法同在带宽线上
        "pred_ratio": naive / fused,
        # P4：GQA 把 KV 字节按 1/G 砍掉 → 时间线性下降
        "pred_gqa_speedup": G if Hkv * G == H else float("nan"),
    }


def iters_for(nbytes: float) -> int:
    """按预计耗时定迭代数，避免小 case 空转、大 case 超时。"""
    est_ms = nbytes / (224e9) * 1e3
    return max(3, min(100, int(300 / max(est_ms, 0.01))))


def pick_L(B: int, H: int, G: int, D: int, need_bytes: float, cap_bytes: float,
           block: int) -> int:
    """选 L 使 KV 工作集 ≥ need_bytes（真的走到 DRAM），且 ≤ cap_bytes（不炸显存）。

    这是本脚本的关键口径：decode 的 case 很容易小到一个 L2 都装得下，
    那时测的是 L2 带宽 + 启动延迟，roofline 的带宽线根本不适用。
    """
    per = 4.0 * B * max(H // G, 1) * D
    L = int(math.ceil(need_bytes / per))
    L = min(L, max(int(cap_bytes / per), block))
    return max(((L + block - 1) // block) * block, block)


# ---------------------------------------------------------------- fused（decode 版 flash）

def build_fused():
    """grid = (B·H,)：每个 program 吃一个 (batch, query head)，沿 L 滚动在线 softmax。

    注意 M=1 → **用不上 tensor core**，s 是 tl.sum 逐元素乘加而不是 tl.dot。
    这正是 decode 与 02 的分水岭：prefill 有 BM 行可矩阵化，decode 只有 1 行。
    """
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _f(Q, K, V, O, L, D: tl.constexpr, BN: tl.constexpr, H: tl.constexpr,
           HKV: tl.constexpr, G: tl.constexpr, scale):
        pid = tl.program_id(0)
        off_b = pid // H
        off_h = pid % H
        off_kv = off_h // G
        offs_d = tl.arange(0, D)
        q = tl.load(Q + pid * D + offs_d).to(tl.float32)          # [D]
        kbase = (off_b * HKV + off_kv) * L * D
        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([D], tl.float32)
        for start in range(0, L, BN):
            offs_n = start + tl.arange(0, BN)
            km = offs_n < L
            k = tl.load(K + kbase + offs_n[:, None] * D + offs_d[None, :],
                        mask=km[:, None], other=0.0).to(tl.float32)   # [BN, D]
            s = tl.sum(q[None, :] * k, 1) * scale                     # [BN]
            s = tl.where(km, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            l_i = l_i * alpha + tl.sum(p, 0)
            v = tl.load(V + kbase + offs_n[:, None] * D + offs_d[None, :],
                        mask=km[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, 0)
            m_i = m_new
        tl.store(O + pid * D + offs_d, (acc / l_i).to(tl.float16))

    def run(q, k, v, out, L, D, BN, H, Hkv, G, scale, warps):
        _f[(q.shape[0] * H,)](q, k, v, out, L, D, BN, H, Hkv, G, scale, num_warps=warps)
        return out

    return run


# ---------------------------------------------------------------- split-K（flash-decode）

def build_split():
    """两段：沿 L 切 NS 段各算部分 (m, l, acc)，再 combine 归并。

    流量与 fused **完全相同**（K/V 每段只读自己那一段，无重读）→ 任何收益
    都只能来自并行度，这使 P3 可被直接检验。
    """
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _s(Q, K, V, PM, PL, PACC, L, D: tl.constexpr, BN: tl.constexpr, H: tl.constexpr,
           HKV: tl.constexpr, G: tl.constexpr, NS: tl.constexpr, chunk, scale):
        pid = tl.program_id(0)
        off_b = pid // H
        off_h = pid % H
        off_kv = off_h // G
        b = tl.program_id(1)
        offs_d = tl.arange(0, D)
        q = tl.load(Q + pid * D + offs_d).to(tl.float32)
        kbase = (off_b * HKV + off_kv) * L * D
        lo = b * chunk
        hi = tl.minimum(lo + chunk, L)
        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([D], tl.float32)
        for start in range(lo, hi, BN):
            offs_n = start + tl.arange(0, BN)
            km = offs_n < hi
            k = tl.load(K + kbase + offs_n[:, None] * D + offs_d[None, :],
                        mask=km[:, None], other=0.0).to(tl.float32)
            s = tl.sum(q[None, :] * k, 1) * scale
            s = tl.where(km, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            l_i = l_i * alpha + tl.sum(p, 0)
            v = tl.load(V + kbase + offs_n[:, None] * D + offs_d[None, :],
                        mask=km[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, 0)
            m_i = m_new
        tl.store(PM + pid * NS + b, m_i)
        tl.store(PL + pid * NS + b, l_i)
        tl.store(PACC + (pid * NS + b) * D + offs_d, acc)

    @triton.jit
    def _c(PM, PL, PACC, O, D: tl.constexpr, NS: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BD)
        dm = offs_d < D
        m = tl.full([BD], float("-inf"), tl.float32)
        l = tl.zeros([BD], tl.float32)
        acc = tl.zeros([BD], tl.float32)
        for s in range(NS):
            ms = tl.load(PM + pid * NS + s)
            ls = tl.load(PL + pid * NS + s)
            mn = tl.maximum(m, ms)
            a = tl.exp(m - mn)
            w = tl.exp(ms - mn)
            xs = tl.load(PACC + (pid * NS + s) * D + offs_d, mask=dm, other=0.0)
            l = l * a + ls * w
            acc = acc * a + xs * w
            m = mn
        tl.store(O + pid * D + offs_d, (acc / l).to(tl.float16), mask=dm)

    def run(q, k, v, out, L, D, BN, H, Hkv, G, scale, warps, ns):
        B = q.shape[0]
        TH = B * H
        chunk = max(int(math.ceil(L / ns)), 1)
        NS = int(math.ceil(L / chunk))
        pm = torch.empty(TH * NS, device="cuda", dtype=torch.float32)
        pl = torch.empty(TH * NS, device="cuda", dtype=torch.float32)
        pacc = torch.empty(TH * NS * D, device="cuda", dtype=torch.float32)
        # 越界段（chunk 用 ceil 后可能少分一段）不会出现：grid 按 NS 实分
        _s[(TH, NS)](q, k, v, pm, pl, pacc, L, D, BN, H, Hkv, G, NS, chunk, scale,
                     num_warps=warps)
        BD = 1 << int(math.ceil(math.log2(D)))
        _c[(TH,)](pm, pl, pacc, out, D, NS, BD, num_warps=max(warps // 2, 1))
        return out

    return run


# ---------------------------------------------------------------- naive（物化 S/P）

def build_naive():
    """三个 kernel，与 02 的 naive 同构；S 用 fp32、P 用 fp16，使流量系数与模型一致。"""
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _qk(Q, K, S, L, D: tl.constexpr, BN: tl.constexpr, H: tl.constexpr,
            HKV: tl.constexpr, G: tl.constexpr, scale):
        pid = tl.program_id(0)
        off_b = pid // H
        off_kv = (pid % H) // G
        offs_d = tl.arange(0, D)
        q = tl.load(Q + pid * D + offs_d).to(tl.float32)
        kbase = (off_b * HKV + off_kv) * L * D
        for start in range(0, L, BN):
            offs_n = start + tl.arange(0, BN)
            km = offs_n < L
            k = tl.load(K + kbase + offs_n[:, None] * D + offs_d[None, :],
                        mask=km[:, None], other=0.0).to(tl.float32)
            s = tl.sum(q[None, :] * k, 1) * scale
            tl.store(S + pid * L + offs_n, s, mask=km)

    @triton.jit
    def _sm(S, P, L, BN: tl.constexpr):
        pid = tl.program_id(0)
        # 第一趟：在线求 max 与 sumexp（读 S）
        m = float("-inf")
        z = 0.0
        for start in range(0, L, BN):
            offs_n = start + tl.arange(0, BN)
            km = offs_n < L
            x = tl.load(S + pid * L + offs_n, mask=km, other=float("-inf"))
            mn = tl.maximum(m, tl.max(x, 0))
            z = z * tl.exp(m - mn) + tl.sum(tl.exp(x - mn), 0)
            m = mn
        # 第二趟：再读一次 S，写归一化后的 P（← S 被读两次，模型里的系数 8 来自这里）
        for start in range(0, L, BN):
            offs_n = start + tl.arange(0, BN)
            km = offs_n < L
            x = tl.load(S + pid * L + offs_n, mask=km, other=float("-inf"))
            tl.store(P + pid * L + offs_n, (tl.exp(x - m) / z).to(tl.float16), mask=km)

    @triton.jit
    def _pv(P, V, O, L, D: tl.constexpr, BN: tl.constexpr, H: tl.constexpr,
            HKV: tl.constexpr, G: tl.constexpr):
        pid = tl.program_id(0)
        off_b = pid // H
        off_kv = (pid % H) // G
        offs_d = tl.arange(0, D)
        vbase = (off_b * HKV + off_kv) * L * D
        acc = tl.zeros([D], tl.float32)
        for start in range(0, L, BN):
            offs_n = start + tl.arange(0, BN)
            km = offs_n < L
            p = tl.load(P + pid * L + offs_n, mask=km, other=0.0).to(tl.float32)
            v = tl.load(V + vbase + offs_n[:, None] * D + offs_d[None, :],
                        mask=km[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(p[:, None] * v, 0)
        tl.store(O + pid * D + offs_d, acc.to(tl.float16))

    def run(q, k, v, out, L, D, BN, H, Hkv, G, scale, warps, S, P):
        TH = q.shape[0] * H
        _qk[(TH,)](q, k, S, L, D, BN, H, Hkv, G, scale, num_warps=warps)
        _sm[(TH,)](S, P, L, BN, num_warps=warps)
        _pv[(TH,)](P, v, out, L, D, BN, H, Hkv, G, num_warps=warps)
        return out

    return run


# ---------------------------------------------------------------- 正确性锚点

def reference(q, k, v, H, Hkv, G, L, D) -> "object":
    """fp32 逐头 eager，真值不来自任何一种被测实现（避免 02 里那种循环论证）。

    逐头循环，峰值 fp32 中间量 = 2·L·D·4 字节（一个头的 K 与 V），与 H 无关 → 可控。
    """
    import torch

    B = q.shape[0]
    out = torch.empty(B, H, D, device=q.device, dtype=torch.float32)
    qf = q.float()
    kf = k.float()
    vf = v.float()
    scale = 1.0 / math.sqrt(D)
    for h in range(H):
        kv = h // G
        kk = kf[0, kv, :L]                                  # [L, D]
        vv = vf[0, kv, :L]
        s = (qf[0, h] * kk).sum(-1) * scale                 # [L]
        p = torch.softmax(s, dim=-1)
        out[0, h] = (p[:, None] * vv).sum(0)
    return out


# ---------------------------------------------------------------- 单行测量

def why(exc: BaseException) -> str | None:
    s = str(exc).lower()
    if "out of memory" in s:
        return "oom"
    if "out of resource" in s:
        return "smem"
    return None


def smem_note(exc: BaseException) -> str:
    import re

    m = re.search(r"Required: (\d+).*?limit: (\d+)", str(exc), re.S)
    if not m:
        return str(exc)[:120]
    need, lim = int(m.group(1)), int(m.group(2))
    return (f"需 {need / 1024:.0f} KB > 每 SM 共享内存上限 {lim / 1024:.0f} KB"
            " → tile × head_dim 在**编译期**就被拒")


def row_for(B, H, G, L, D, BN, warps, splits, tflops, bw, sdpa_bench, l2_bytes=0):
    import torch
    import triton

    Hkv = max(H // G, 1)
    m = model(B, H, G, L, D)
    # bench 循环每轮重读同一份 K/V ⇒ 工作集 ≤ L2 时测的是 L2 带宽，不是 DRAM。
    # 这条判据必须内建，否则 roofline 的带宽线不适用（第一版就在这上面误判过四次押注）。
    m["resident"] = l2_bytes > 0 and m["kv_bytes"] <= 1.5 * l2_bytes
    m["ws_mb"] = m["kv_bytes"] / 1024**2
    scale = 1.0 / math.sqrt(D)
    q = (torch.randn(B, H, D, device="cuda", dtype=torch.float16) * 0.5)
    k = (torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.float16) * 0.5)
    v = (torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.float16) * 0.5)
    out = torch.empty(B, H, D, device="cuda", dtype=torch.float16)

    fused = build_fused()
    spl = build_split()
    naive = build_naive()
    S = torch.empty(B * H, L, device="cuda", dtype=torch.float32)
    P = torch.empty(B * H, L, device="cuda", dtype=torch.float16)

    it = iters_for(m["fused_bytes"])
    row = {"B": B, "H": H, "G": G, "L": L, "D": D, "BN": BN, "warps": warps, "model": m}

    def timeit(fn, nbytes):
        ms = bench(fn, warmup=3, iters=it)
        secs = ms / 1e3
        return {
            "ms": ms,
            "tflops": m["flops"] / secs / 1e12,
            "tf_share": (m["flops"] / secs / 1e12) / tflops,
            "bw": nbytes / secs / 1e9,
            "bw_share": nbytes / secs / 1e9 / bw,
        }

    try:
        ref = reference(q, k, v, H, Hkv, G, L, D)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        ref = None

    for tag, runner, nbytes in (
        ("fused", lambda: fused(q, k, v, out, L, D, BN, H, Hkv, G, scale, warps),
         m["fused_bytes"]),
        ("naive", lambda: naive(q, k, v, out, L, D, BN, H, Hkv, G, scale, warps, S, P),
         m["naive_bytes"]),
    ):
        try:
            out.zero_()
            runner()
            torch.cuda.synchronize()
            d = None
            if ref is not None:
                d = float((out.float().reshape(B, H, D)[0] - ref[0]).abs().max())
            r = timeit(runner, nbytes)
            r["err"] = d
            row[tag] = r
        except Exception as exc:  # noqa: BLE001
            row[tag] = {"err_kind": why(exc) or "other",
                        "msg": smem_note(exc) if why(exc) == "smem" else str(exc)[:90]}

    for ns in splits:
        key = f"split{ns}"
        try:
            o2 = torch.empty(B, H, D, device="cuda", dtype=torch.float16)
            spl(q, k, v, o2, L, D, BN, H, Hkv, G, scale, warps, ns)
            torch.cuda.synchronize()
            d = None
            if ref is not None:
                d = float((o2.float()[0] - ref[0]).abs().max())
            # partial 缓冲的额外流量：TH·NS·(2+2+D)·4B
            extra = B * H * ns * (8 + 4 * D)
            r = timeit(lambda: spl(q, k, v, o2, L, D, BN, H, Hkv, G, scale, warps, ns),
                       m["fused_bytes"] + extra)
            r["err"] = d
            r["ns"] = ns
            r["programs"] = B * H * ns
            row[key] = r
        except Exception as exc:  # noqa: BLE001
            row[key] = {"err_kind": why(exc) or "other", "ns": ns,
                        "msg": smem_note(exc) if why(exc) == "smem" else str(exc)[:90]}

    if sdpa_bench:
        try:
            from torch.nn.functional import scaled_dot_product_attention as sdpa

            q4 = q.unsqueeze(2)                     # [B,H,1,D] ← 必须给 query 维
            k4 = k.unsqueeze(0) if k.dim() == 3 else k
            v4 = v.unsqueeze(0) if v.dim() == 3 else v
            kw = {}
            try:
                o3 = sdpa(q4, k4, v4, is_causal=False, enable_gqa=(H != Hkv))
                kw = {"enable_gqa": (H != Hkv)}      # 计时调用必须带同一组参数
            except TypeError:                        # 老 torch 无 enable_gqa
                if H != Hkv:
                    raise
                o3 = sdpa(q4, k4, v4, is_causal=False)
            torch.cuda.synchronize()
            d = None
            if ref is not None:
                d = float((o3.squeeze(2).float()[0] - ref[0]).abs().max())
            r = timeit(lambda: sdpa(q4, k4, v4, is_causal=False, **kw), m["fused_bytes"])
            r["err"] = d
            row["sdpa"] = r
        except Exception as exc:  # noqa: BLE001
            row["sdpa"] = {"err_kind": "other", "msg": str(exc)[:90]}

    del q, k, v, out, S, P
    torch.cuda.empty_cache()
    return row


# ---------------------------------------------------------------- 报告

def mark(ok) -> str:
    return "✓ 成立" if ok is True else ("✗ 被推翻" if ok is False else "△ 数据不足")


def report(rows, probe, tflops, bw, G, D, BN, sm, bw_read=0.0) -> int:
    m = rows[0]["model"]
    ridge = tflops * 1e12 / (bw * 1e9)
    print("\n=== 标定（每次重跑，不沿用）===")
    print(f"    fp16 GEMM 天花板 {tflops:.2f} TFLOPS · copy 带宽天花板 {bw:.0f} GB/s"
          f" · 屋脊点 {ridge:.1f} FLOP/byte · SM 数 {sm}")
    read_ok = bool(bw_read) and bw_read >= bw * 0.98
    ceil_bw = bw_read if read_ok else bw        # 后面所有"上限"统一用它，避免拿坏尺子下结论
    if bw_read:
        print(f"    纯读上限 {bw_read:.0f} GB/s（copy 是 R+W 混合口径，作为读上限会低估 "
              f"{(bw_read / bw - 1) * 100:+.0f}%）→ 下面凡表观带宽 >100% 的，都拿这条重新量")
        if not read_ok:
            print("    ⚠ 纯读上限测得**低于** copy 上限 → 物理上不可能（纯读是 copy 的子集），"
                  "说明这把尺子本次失效（时钟抖动/占用）。\n"
                  "      因此 P6 只能判「不可判定」，**不能判被推翻** —— 用一把坏尺子否决押注"
                  "和用一把好尺子放行一样不负责。")

    print("\n=== 模型（跑前写死）===")
    print(f"    AI_fused = {m['ai_fused']:.3f}（理论值 = G = {G}；差 {abs(m['ai_fused'] - G) / G * 100:.1f}% "
          f"来自 Q 读 + O 写那点固定开销）  ← 与 L、D 无关")
    print(f"    AI_naive = G/(1+4G/D) = {m['ai_naive']:.3f}")
    print(f"    屋脊点 {ridge:.1f} → 两种写法的 AI 都远低于它 ⇒ **都钉在带宽线上**，"
          "tiling 无法改变 regime")
    print(f"    P2 预测倍数 = naive字节/fused字节 = {m['pred_ratio']:.3f}×"
          f"（≈1+4G/D={1 + 4 * G / D:.3f}）   ← 02 在同样口径下是 4.00×")
    cap_copy = m["ai_fused"] / ridge * 100
    cap_read = (m["ai_fused"] * bw_read * 1e9 / (tflops * 1e12) * 100) if read_ok else None
    print(f"    算力份额上限 = AI/屋脊点 = {cap_copy:.2f}%（copy 口径）"
          + (f"；按纯读上限算是 {cap_read:.2f}% ← 应以这条为上界" if cap_read else ""))
    print("    ⇒ decode 的算力天花板只有 **1% 量级**，且这是**物理**而不是写法问题："
          "任何 kernel 都改不了 AI≡G。")

    def ok_row(r, key):
        x = r.get(key)
        return x if isinstance(x, dict) and "ms" in x else None

    print("\n=== 实测：L 扫描（B·H=%d, G=%d, D=%d, BN=%d）===" % (
        rows[0]["B"] * rows[0]["H"], G, D, BN))
    print("      L     KV/MB  驻留?  fused ms  naive ms   实测倍数   预测倍数"
          "  fused带宽%  fused算力%  naive带宽%     误差")
    ratios = []
    shares = []
    for r in rows:
        f = ok_row(r, "fused")
        n = ok_row(r, "naive")
        if f is None:
            print(f"  {r['L']:6d}   fused 失败："
                  f"{(r.get('fused') or {}).get('msg', (r.get('fused') or {}).get('err_kind', 'n/a'))}")
            continue
        mm = r["model"]
        res = "L2 内" if mm["resident"] else "  DRAM"
        if n is not None:
            rt = n["ms"] / f["ms"]
            nstr = f"{n['ms']:8.3f}"
            nshare = f"{n['bw_share'] * 100:.0f}%"
        else:
            rt = float("nan")
            nstr = "     —  "
            nshare = f"失败:{(r.get('naive') or {}).get('err_kind', '')}"
        # 押注只对**未被 L2 吞掉**的行成立；驻留行测的是 L2 带宽，不能拿去对带宽线
        if not mm["resident"]:
            if n is not None:
                ratios.append((rt, mm["pred_ratio"], r["L"]))
            shares.append((f["bw_share"], f["tf_share"], r["L"], f["bw"]))
        err = f.get("err")
        errs = "   —  " if err is None else f"{err:.1e}"
        print(f"  {r['L']:6d}  {mm['ws_mb']:7.1f}  {res}   {f['ms']:8.3f}  {nstr}    "
              f"{rt:7.3f}×  {mm['pred_ratio']:8.3f}     "
              f"{f['bw_share'] * 100:7.1f}%   {f['tf_share'] * 100:8.2f}%   "
              f"{nshare:>9}   {errs}")
    if any(r["model"]["resident"] for r in rows):
        print("    （标 L2 内的行：同一份 KV 被 bench 循环反复读且装得进 L2 → "
              "测的是 L2 带宽，不纳入 P1/P2 对账）")

    def best_gain(row):
        """该行最大 NS 的 split 相对 fused 的加速比 → (ns, gain)。"""
        f = row.get("fused")
        if not (isinstance(f, dict) and "ms" in f):
            return None
        cands = [v for k, v in row.items()
                 if k.startswith("split") and isinstance(v, dict) and "ms" in v]
        if not cands:
            return None
        top = max(cands, key=lambda c: c["ns"])
        return top["ns"], f["ms"] / top["ms"], top

    print("\n=== 实测：split-K 扫描（P3：只看填充度，不看 L）===")
    BH = rows[0]["B"] * rows[0]["H"]
    print(f"    A) 已填满对照：B·H = {BH} = {BH / sm:.1f}×SM({sm})，主表三档 L")
    print("      L   programs   NS_best   最大NS增益  fused带宽%  split后带宽%")
    filled_gains = []
    for r in rows:
        if r["model"]["resident"]:
            continue
        bg = best_gain(r)
        if not bg:
            print(f"      {r['L']:6d}   split 未取数")
            continue
        ns, gn, sp = bg
        filled_gains.append((r["L"], ns, gn, r["fused"]["bw_share"]))
        print(f"      {r['L']:6d}   {BH * ns:7d}      {ns:<3}      {gn:6.2f}×   "
              f"{r['fused']['bw_share'] * 100:7.1f}%   {sp['bw_share'] * 100:6.1f}%"
              f"{'  ← fused 已贴线' if r['fused']['bw_share'] > 0.9 else '  ← fused 没贴线'}")

    print(f"\n    B) 未填满探针：B·H = {probe['BH']} = {probe['BH'] / sm:.2f}×SM，"
          f"KV {probe.get('ws_mb', 0.0):.0f} MB（L2 {probe.get('l2_mb', 0.0):.0f} MB）")
    print("      NS   programs   ms      相对 fused   表观带宽%   误差")
    fm = probe["fused_ms"]
    for s in probe["splits"]:
        if "ms" not in s:
            print(f"    {s.get('ns', '?'):>3}    失败：{s.get('msg', '')}")
            continue
        print(f"    {s['ns']:>3}   {s['programs']:>7}   {s['ms']:7.3f}   "
              f"{fm / s['ms']:6.2f}×     {s['bw_share'] * 100:6.1f}%    "
              f"{(s['err'] if s.get('err') is not None else float('nan')):.1e}")
    if probe.get("sdpa"):
        sd = probe["sdpa"]
        best = min((s["ms"] for s in probe["splits"] if isinstance(s, dict) and "ms" in s),
                   default=float("nan"))
        if "ms" in sd:
            rel = best / sd["ms"] - 1
            vsd = "**持平**" if abs(rel) < 0.1 else f"差 {rel:+.0%}"
            print(f"    官方 SDPA 参照：{sd['ms']:.3f} ms = 我 fused 的 1/{fm / sd['ms']:.1f}；"
                  f"但我最好的 split（{best:.3f} ms）与它{vsd}"
                  f"（sdpa 误差 {sd.get('err', float('nan')):.1e}）")
            if "bw" in sd and read_ok:
                print(f"      SDPA 按**唯一字节**折算是 {sd['bw']:.0f} GB/s = 纯读上限的 "
                      f"{sd['bw'] / ceil_bw * 100:.0f}% → 官方在 B·H={probe['BH']} 这种"
                      f"极端低填充下仍然打满 DRAM，\n"
                      f"      说明差距不在算法，在我的 kernel **每 program 发不出足够的访存请求**"
                      f"（以及 G>1 时的冗余读）。")
        else:
            print(f"    官方 SDPA 参照：未取得 —— {sd.get('msg', '')}")

    print("\n=== 押注对账 ===")
    ok_p1 = None
    ok_p6 = None
    if shares:
        bs = [x[0] for x in shares]
        ts = [x[1] for x in shares]
        abs_bw = [x[3] for x in shares]
        capf = (cap_read / 100.0) if cap_read else (m["ai_fused"] / ridge)
        ok_p1 = all(b > 0.45 for b in bs) and all(t < capf * 1.6 for t in ts)
        print(f"  P1 fused 表观带宽 {min(bs) * 100:.0f}–{max(bs) * 100:.0f}%（copy 口径）、"
              f"算力 {min(ts) * 100:.2f}–{max(ts) * 100:.2f}% vs 理论上限 {capf * 100:.2f}%"
              f"（×1.6 容差）→ 押「贴带宽线、算力只 ~G/屋脊点」：{mark(ok_p1)}")
        peak = max(abs_bw)
        if read_ok:
            ok_p6 = peak <= bw_read * 1.05
            print(f"  P6 fused 实测读带宽最大 {peak:.0f} GB/s vs 纯读上限 {bw_read:.0f} GB/s"
                  f"（{peak / bw_read * 100:.1f}%）→ 押「decode 无重读，不可能超过读上限」："
                  f"{mark(ok_p6)}")
            if ok_p6 and max(bs) > 1.05:
                print(f"     → 按 copy 口径会报 {max(bs) * 100:.0f}%（>100% 看似物理破了），"
                      "但那是**天花板口径错**：copy 一半带宽花在写上，decode 是纯读。\n"
                      "       所以这条既不支持『重读』也不否定 02 的归因 —— 02 里 >100% 的"
                      "解释仍待远端或纯读口径复核。")
            elif not ok_p6:
                print("     ⚠ 连纯读上限都被超过 → 流量模型漏算了字节，"
                      "decode 结构上没有重复读项，那就是模型或计时错了，必须回查。")
        elif bw_read:
            print(f"  P6 纯读上限本次标定失效（{bw_read:.0f} < copy {bw:.0f} GB/s）→ "
                  f"实测 {peak:.0f} GB/s 无合格对照值：{mark(None)}")
        else:
            ok_p6 = max(bs) <= 1.05
            print(f"  P6 表观带宽最大值 {max(bs) * 100:.1f}%（copy 口径，阈值 105%）→ "
                  f"押「decode 无重读，必 ≤100%」：{mark(ok_p6)}")
        if max(bs) > 1.05:
            print("     （02 曾把 >100% 归因为『重读被 L2 吸收』；decode 没有重读项，"
                  "所以这里是对那条归因的**独立复现检验**。）")
    if ratios:
        devs = [a / b - 1 for a, b, _ in ratios]
        ok_p2 = all(abs(d) < 0.25 for d in devs)
        print(f"  P2 实测倍数 {min(x[0] for x in ratios):.2f}–{max(x[0] for x in ratios):.2f}× vs "
              f"预测 {ratios[0][1]:.2f}×，偏差 {min(devs) * 100:+.0f}%～{max(devs) * 100:+.0f}%"
              f"（容差 25%）→ {mark(ok_p2)}")
        print(f"     对照 02：同口径下 prefill 是 **4.00×**。差异不是写法好坏，"
              "而是「被消除的物化量」从 Θ(N²) 掉到 Θ(L)。")
        if max(abs(d) for d in devs) > 0.15:
            print("     ⚠ 偏差这么大时先看主表的 fused带宽% / naive带宽% 两列：**是 naive 掉线，还是 fused 超额**？")
            print("       `1+4G/D` 本质是『两条路径**都贴线**时的流量比』。低并行（小 --heads / 小 batch）下")
            print("       naive 有 3 个 kernel、两段串行 HBM 往返，会比单 kernel 的 fused **更早发不满访存请求**")
            print("       → 于是多付出的不只是那点字节，还有两次没跑满的等待，倍数被抬到 1.3× 量级。")
            print("       ⚠ 这条**不给补三态门**：P4 原文自带「带宽受限的签名」这个前提才配门，P2 原文什么都没押。")
            print("         所以偏差压到容差线附近时，该报的是「判定不稳」，而不是从两次 run 里挑一个好看的写进结论。")
    else:
        print("  P2 未取得 naive 数据 → 无法对账")

    pws = probe.get("ws_mb", 0.0)
    pl2 = probe.get("l2_mb", 0.0)
    unfilled_gain = None
    for s in probe["splits"]:
        if "ms" in s and s["ns"] == max(x.get("ns", 0) for x in probe["splits"] if isinstance(x, dict)):
            unfilled_gain = fm / s["ms"]
    print("  P3 押「split-K 收益只取决于填充度、与 L 无关」→ 拆成三半分别对账：")
    if unfilled_gain is None:
        print("     ① 未填满端：探针未取数 → 无法对账")
    elif pl2 > 0 and pws <= 1.5 * pl2:
        print(f"     ① 未填满端：探针 KV {pws:.0f} MB ≤ 1.5×L2({pl2:.0f} MB) → 测的是 L2 带宽"
              f" + 启动延迟，带宽线不适用 → {mark(None)}")
    else:
        print(f"     ① 未填满端 B·H={probe['BH']}={probe['BH'] / sm:.2f}×SM、KV {pws:.0f} MB"
              f"（DRAM 域）：最大 NS 带来 {unfilled_gain:.2f}×（押 >1.5×）→ "
              f"{mark(unfilled_gain > 1.5)}")
    if filled_gains:
        gvals = [g for _, _, g, _ in filled_gains]
        bws = [b for _, _, _, b in filled_gains]
        print(f"     ② 已填满端 B·H={BH}={BH / sm:.1f}×SM，L="
              f"{','.join(str(l) for l, _, _, _ in filled_gains)}：增益 {min(gvals):.2f}–{max(gvals):.2f}×"
              f"（押 ≈1，即 split 只是白活）→ {mark(max(gvals) < 1.15)}")
        if max(gvals) >= 1.15:
            print(f"     ⚠ **押注的预测变量选错了**：这里 B·H = {BH / sm:.1f}×SM 早就不缺 program，"
                  f"split 仍有 {max(gvals):.2f}×。\n"
                  f"       真正决定收益的是 **fused 自己贴没贴带宽线**（本组 "
                  f"{min(bws) * 100:.0f}–{max(bws) * 100:.0f}%）。贴线 → 并行度再高也白活；\n"
                  f"       没贴线（每 program 的访存请求数不足）→ 加 program 仍在补带宽。\n"
                  f"       ⇒ 修正：**split-K 的收益上限 = min(NS, 未饱和的带宽缺口)**，"
                  "「B·H ≥ SM」只是它的粗略代理，不是原因。")
        if len(gvals) >= 2:
            print(f"     ③ 与 L 无关：已填满端跨 {len(gvals)} 档 L 极差 "
                  f"{max(gvals) - min(gvals):.2f}（押 <0.15）→ "
                  f"{mark((max(gvals) - min(gvals)) < 0.15)}")
    else:
        print("     ② 已填满端：主表无 split 数据 → 无法对账（--splits 需含 >1 的值）")

    dims = probe.get("dims")
    if dims and len(dims) >= 2:
        dws = dims[0][2]
        dbh = probe.get("dims_BH") or 0
        dok = dws > 1.5 * pl2
        dbw = [x[2] * 1024**2 / (x[1] / 1e3) / 1e9 for x in dims]
        sat = (max(dbw) / ceil_bw) if ceil_bw else 0.0
        lab4 = "纯读" if read_ok else "copy"
        print(f"  P4 固定 L={probe.get('dims_L', '?')}、只改 D：时间比应≈D 之比（带宽受限签名）"
              f"  [KV 工作集 {dws:.0f} MB{'，DRAM 域' if dok else '，≤1.5×L2 → 不可用'}]")
        print(f"      D   唯一KV MB     fused ms   唯一流量GB/s   ÷{lab4}上限")
        for (d, ms, ws), bv in zip(dims, dbw):
            print(f"     {d:<4} {ws:9.0f}  {ms:11.3f}   {bv:10.0f}      {bv / ceil_bw * 100:5.0f}%")
        prev = None
        ok_p4 = None if not dok else True
        for d, ms, ws in dims:
            if prev:
                tr = ms / prev[1]
                pd = d / prev[0]
                if dok and sat >= 0.6 and abs(tr / pd - 1) > 0.25:
                    ok_p4 = False
                print(f"      D {prev[0]:>3}→{d:<3}：时间 ×{tr:.2f}（D 之比 {pd:.2f}）")
            prev = (d, ms, ws)
        if dok and sat < 0.6:
            ok_p4 = None
            print(f"     ⚠ 探针是 batch=1 → 只有 {dbh} 个 program，唯一流量最高 {max(dbw):.0f} GB/s"
                  f" = {lab4}上限的 {sat * 100:.0f}%\n"
                  f"       → **压根没跑在带宽线上**。而 P4 押的原文是「时间 ∝ D（**带宽受限的签名**）」，"
                  f"它只在贴线时才该成立，\n"
                  f"         所以这一档**既不能判成立也不能判推翻**——判子没进到被押的场景里。\n"
                  f"       这不是给押注找台阶：「未贴线时 ∝D 失效」正是 P4b 那条机制（瓶颈换到并行度）"
                  f"**预测到的**行为；\n"
                  f"         贴线的 run 里这条成立与否，见 results.md §03。")
        print(f"     → 押「时间 ∝ D 而非与 D 无关」：{mark(ok_p4)}")

    gs = sorted(probe.get("gqa") or [], key=lambda x: x[0])
    if gs and len(gs) >= 2:
        gws = gs[0][3]
        gok = gws > 1.5 * pl2
        print(f"  P4b 固定 L={probe.get('gqa_L', '?')}、只改 G：时间比应≈1/G 之比（KV 字节 ∝ 1/G），"
              f"且 AI 应 = G  [唯一 KV {gws:.0f} MB{'，DRAM 域' if gok else '，≤1.5×L2 → 不可用'}]")
        print("      G   唯一KV   请求KV   fused ms   唯一流量GB/s  请求流量GB/s   AI")
        for g, ms, ai, ws, req in gs:
            sec = ms / 1e3
            print(f"      {g:<3} {ws:7.0f}  {req:7.0f}  {ms:8.3f}   "
                  f"{ws * 1024**2 / sec / 1e9:9.0f}    {req * 1024**2 / sec / 1e9:9.0f}"
                  f"        {ai:.2f}")
        ok_p4b = None if not gok else True
        if gok:
            t0, t1 = gs[0][1], gs[-1][1]
            pr = gs[-1][0] / gs[0][0]
            dev = abs((t1 / t0) / (1 / pr) - 1)
            ok_p4b = dev < 0.3
            print(f"     G {gs[0][0]}→{gs[-1][0]}：时间 ×{t1 / t0:.2f}，押 1/{pr:.0f}"
                  f"（={1 / pr:.2f}×）→ 偏差 {dev * 100:.0f}%")
            if not ok_p4b:
                rreq = [x[4] * 1024**2 / (x[1] / 1e3) / 1e9 for x in gs]
                floor = gs[-1][3] * 1024**2 / (ceil_bw * 1e9) * 1e3
                lab = "纯读" if read_ok else "copy"
                print(f"     判决证据：G={gs[-1][0]} 的 DRAM 下界只有 {floor:.2f} ms"
                      f"（唯一 {gs[-1][3]:.0f} MB ÷ {lab}上限 {ceil_bw:.0f}），"
                      f"实测 {gs[-1][1]:.2f} ms = 下界的 {gs[-1][1] / floor:.1f}×\n"
                      f"       → 这一档**压根没跑在 DRAM 带宽线上**，所以省下的 KV 字节换不来时间。\n"
                      f"       请求量三档**完全相同**（每个 query 头各自扫一遍整份 KV，"
                      f"GQA 只是让它们指向同一块物理内存）：")
                if max(rreq) > ceil_bw:
                    print(f"         含冗余请求带宽最高 {max(rreq):.0f} GB/s **已超过** {lab}上限 "
                          f"{ceil_bw:.0f} → 超出部分只能由 L2 承接，\n"
                          f"         限速的是 L2 / 请求发射率，不是显存带宽。")
                else:
                    print(f"         含冗余请求带宽最高只有 {max(rreq):.0f} GB/s，"
                          f"连 {lab}上限 {ceil_bw:.0f} 的 {max(rreq) / ceil_bw * 100:.0f}% 都没到 →\n"
                          f"         瓶颈是**并行度本身**（program 太少、每 program 的访存请求串在依赖链上），"
                          f"跟 GQA 无关。")
                print(f"       ⇒ GQA 在 decode 上省的是**显存容量**，不自动省时间；要省时间得把整组"
                      f" G 个 query 头塞进**同一个 program**\n"
                      f"         （M=G），让一份 K/V tile 服务 G 次 QKᵀ。附带好处：M=G>1 之后"
                      f" QKᵀ 可以用 tl.dot → **decode 才吃得上 tensor core**\n"
                      f"         （M=1 时是逐元素乘加，见 build_fused 注释）——02 的算力优势"
                      f"正是从这里漏掉的。")
        print(f"     → 押「GQA 省的是 KV 字节，时间 ∝ 1/G」：{mark(ok_p4b)}")

    ran = [r["L"] for r in rows if ok_row(r, "naive")]
    failed = [(r["L"], (r.get("naive") or {}).get("err_kind", "") or
               (r.get("naive") or {}).get("msg", "")) for r in rows if ok_row(r, "naive") is None]
    mlast = model(rows[-1]["B"], rows[-1]["H"], G, rows[-1]["L"], D)
    print(f"  P5 naive 跑通的 L：{ran}；失败：{failed or '无'}")
    print(f"     中间量峰值是**线性项** {mlast['sp_bytes'] / 1024 ** 2:.0f} MB"
          f"（Θ(B·H·L)，L={rows[-1]['L']}）—— 对照 02 里 N=8192 的 Θ(T·N²)=8192 MB 直接 OOM"
          f" → {mark(bool(ran) and len(ran) == len(rows))}")

    print("\n=== 统一规则（02 + 03 合起来的那条判据）===")
    print(f"    大倍数 ⟺ AI_naive < 屋脊点 < AI_fused（tiling 改变了 regime）")
    print(f"    prefill(02)：AI_naive = 2D/5 = {2 * D / 5:.1f} < 屋脊点 {ridge:.1f}"
          f" < AI_fused(实测已顶算力线) → **实测 4.00×**")
    print(f"    decode (03)：AI_naive = {m['ai_naive']:.2f} ≤ AI_fused = {m['ai_fused']:.2f}"
          f" ≪ 屋脊点 {ridge:.1f} → **不改 regime** → 押倍数退化为纯流量比 {m['pred_ratio']:.2f}×")
    print("    ⇒ 结论的边界：**『flash 比 naive 快几倍』不是一个常数，也不该被当成 kernel 写法的"
          "固有优劣**；\n      它等于『被消除的中间物化量』与『总流量』之比，并且只在它能跨过屋脊点时才放大。\n"
          "      同一份在线 softmax，在 prefill 上值 4 倍，在 decode 上值 "
          f"{ratios[0][1] if ratios else float('nan'):.2f} 倍。")
    if gs and len(gs) >= 2:
        gr = gs[-1][0] / gs[0][0]
        gt = gs[-1][1] / gs[0][1]
        print(f"    ⚠ 模型自身的边界（P4b 逼出来的，别把 AI_fused=G 当成万能式）：roofline 横坐标取"
              f"**唯一 DRAM 字节**\n"
              f"      还是**含冗余的请求字节**，取决于冗余是不是真被 L2 承接。GQA 那组唯一字节降 "
              f"{gr:.0f}× 而时间只降 {(1 - gt) * 100:.0f}%\n"
              f"      → 此时『AI = G』高估了可达性：它成立的前提是 kernel 已经跑在 DRAM 线上，"
              f"而每 program 的请求数不足时\n"
              f"        根本跑不到那条线上。\n"
              f"      工程含义：**GQA 的时间收益要先补足并行度（M=G 融进一个 program）才谈得上**，"
              f"否则省的是显存不是时间。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="decode attention 的三种写法与 roofline 对账")
    ap.add_argument("--batch", type=int, default=4,
                    help="decode 是带宽受限的，batch 太小会整份 KV 落进 L2 → 测不到 DRAM")
    ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--groups", type=int, default=1, help="GQA 组数（H_kv = H/groups）")
    ap.add_argument("--lens", type=int, nargs="+", default=[4096, 16384, 65536])
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--block", type=int, default=128, help="BN：沿 L 的 tile")
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--probe-heads", type=int, default=2,
                    help="P3 用的小并行度（B·H ≪ SM），0 表示跳过探针")
    ap.add_argument("--sdpa-bench", action="store_true")
    ap.add_argument("--copy-mb", type=float, default=128.0)
    ap.add_argument("--gemm", type=int, default=4096)
    a = ap.parse_args()

    if not _require_cuda():
        return 0
    import torch

    if not is_pow2(a.dim):
        print(f"--dim 必须是 2 的幂（tl.arange 限制），收到 {a.dim}。")
        return 2
    if not is_pow2(a.block):
        print(f"--block 必须是 2 的幂，收到 {a.block}。")
        return 2
    if a.heads % a.groups:
        print(f"--heads({a.heads}) 必须能被 --groups({a.groups}) 整除。")
        return 2

    p = torch.cuda.get_device_properties(0)
    sm = p.multi_processor_count
    print(f"机器：{p.name} · SM {sm} · L2 {p.L2_cache_size / 1024 / 1024:.0f} MB · "
          f"显存 {p.total_memory / 1024**3:.2f} GB")
    tflops, bw = calibrate(a.copy_mb, a.gemm)
    bw_read = calibrate_read(a.copy_mb, sm, a.warps)
    print(f"标定：fp16 GEMM {tflops:.2f} TFLOPS · copy {bw:.0f} GB/s · "
          f"纯读 {bw_read:.0f} GB/s · 屋脊点 {tflops * 1e12 / (bw * 1e9):.1f} FLOP/byte")

    m0 = model(a.batch, a.heads, a.groups, max(a.lens), a.dim)
    print(f"预算：最大 case（L={max(a.lens)}）的 naive 总流量 "
          f"{m0['naive_bytes'] / 1024**2:.1f} MB，其中中间量 S/P 只占 "
          f"{m0['sp_bytes'] / 1024**2:.2f} MB —— **线性于 L**，与 02 的 Θ(N²) 悬崖对照"
          f"（02 里 N=8192 光 S+P 就要 8192 MB）")
    need = m0["naive_bytes"] / 1024**3
    if need > p.total_memory / 1024**3 * 0.6:
        print("→ 该 case 可能撞显存墙，naive 会记为失败行（这本身就是结论的一部分）。")

    rows = []
    for L in a.lens:
        r = row_for(a.batch, a.heads, a.groups, L, a.dim, a.block, a.warps,
                    [s for s in a.splits if s > 1], tflops, bw, a.sdpa_bench,
                    p.L2_cache_size)
        rows.append(r)
        f = r.get("fused") or {}
        n = r.get("naive") or {}
        if "ms" in f and "ms" in n:
            print(f"  L={L:6d}  fused {f['ms']:8.3f} ms（带宽 {f['bw_share'] * 100:5.1f}%）"
                  f"  naive {n['ms']:8.3f} ms  倍数 {n['ms'] / f['ms']:.3f}×  "
                  f"误差 {f.get('err', float('nan')):.1e}")
        elif "ms" in f:
            print(f"  L={L:6d}  fused {f['ms']:8.3f} ms（带宽 {f['bw_share'] * 100:5.1f}%）"
                  f"  naive 未取得：{n.get('msg', n.get('err_kind', 'n/a'))}")
        else:
            print(f"  L={L:6d}  fused 未取得：{f.get('msg', f.get('err_kind', 'n/a'))}")

    # 探针。L 一律自动放大到「KV 工作集 ≥ 4×L2 且不超显存」，否则测的是 L2 带宽 +
    # 启动延迟，P3/P4 根本无法对账（第一版就栽在这里，四条押注假性被推翻）。
    probe = {"BH": 0, "splits": [], "fused_ms": float("nan"), "dims": [], "gqa": [],
             "l2_mb": p.L2_cache_size / 1024**2, "ws_mb": 0.0, "dims_L": 0, "gqa_L": 0,
             "dims_BH": 0}
    needb = 4 * p.L2_cache_size
    capb = 0.30 * p.total_memory
    fr = build_fused()

    # 探针 A：低填充（B·H ≪ SM）→ 验 P3
    if a.probe_heads:
        La = pick_L(1, a.probe_heads, a.groups, a.dim, needb, capb, a.block)
        rr = row_for(1, a.probe_heads, a.groups, La, a.dim, a.block, a.warps,
                     a.splits, tflops, bw, a.sdpa_bench, p.L2_cache_size)
        probe["BH"] = a.probe_heads
        probe["ws_mb"] = rr["model"]["kv_bytes"] / 1024**2
        probe["fused_ms"] = rr["fused"]["ms"] if "ms" in rr.get("fused", {}) else float("nan")
        probe["splits"] = [rr[f"split{s}"] for s in a.splits if f"split{s}" in rr]
        probe["sdpa"] = rr.get("sdpa")
        if probe["ws_mb"] < 1.5 * probe["l2_mb"]:
            print(f"  ⚠ 低填充探针 KV={probe['ws_mb']:.0f} MB < 1.5×L2（显存容不下所需 L）"
                  " → P3 不可判定")

    # 探针 B：固定 L、只改 D → 验 P4（时间 ∝ D 是带宽受限的签名）
    Ld = pick_L(1, a.heads, 1, 32, needb, capb, a.block)
    probe["dims_L"] = Ld
    probe["dims_BH"] = a.heads          # 探针是 batch=1，所以 program 数就是 heads
    for d in (32, 64, 128):
        if d == a.dim:
            continue
        try:
            mb = model(1, a.heads, 1, Ld, d)
            if mb["kv_bytes"] > capb:
                print(f"  D={d} 跳过：KV {mb['kv_bytes'] / 1024**2:.0f} MB 超预算")
                continue
            qd = torch.randn(1, a.heads, d, device="cuda", dtype=torch.float16) * 0.5
            kd = torch.randn(1, a.heads, Ld, d, device="cuda", dtype=torch.float16) * 0.5
            vd = torch.randn_like(kd)
            od = torch.empty_like(qd)
            ms = bench(lambda: fr(qd, kd, vd, od, Ld, d, a.block, a.heads, a.heads, 1,
                                  1.0 / math.sqrt(d), a.warps),
                       warmup=3, iters=iters_for(mb["fused_bytes"]))
            probe["dims"].append((d, ms, mb["kv_bytes"] / 1024**2))
            del qd, kd, vd, od
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            print(f"  D={d} 探针失败：{str(exc)[:80]}")

    # 探针 C：固定 L 与 query 头数、只改 G → 验 P4b（时间 ∝ 1/G）
    Lg = pick_L(1, a.heads, 8, a.dim, needb, capb, a.block)
    probe["gqa_L"] = Lg
    for g in (1, a.groups, 4, 8):
        if g > a.heads or a.heads % g or any(x[0] == g for x in probe["gqa"]):
            continue
        try:
            gm = model(1, a.heads, g, Lg, a.dim)
            if gm["kv_bytes"] > capb:
                print(f"  G={g} 跳过：KV 超预算")
                continue
            hkv = max(a.heads // g, 1)
            qg = torch.randn(1, a.heads, a.dim, device="cuda", dtype=torch.float16) * 0.5
            kg = torch.randn(1, hkv, Lg, a.dim, device="cuda", dtype=torch.float16) * 0.5
            vg = torch.randn_like(kg)
            og = torch.empty_like(qg)
            ms = bench(lambda: fr(qg, kg, vg, og, Lg, a.dim, a.block, a.heads, hkv,
                                  g, 1.0 / math.sqrt(a.dim), a.warps),
                       warmup=3, iters=iters_for(gm["fused_bytes"]))
            probe["gqa"].append((g, ms, gm["ai_fused"], gm["kv_bytes"] / 1024**2,
                                 4.0 * 1 * a.heads * Lg * a.dim / 1024**2))
            del qg, kg, vg, og
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            print(f"  G={g} 探针失败：{str(exc)[:80]}")

    return report(rows, probe, tflops, bw, a.groups, a.dim, a.block, sm, bw_read)


if __name__ == "__main__":
    sys.exit(main())
