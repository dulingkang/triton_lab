#!/usr/bin/env python3
"""Triton lab 04 — matmul：铺砖三边各自决定什么，以及什么时候"tile 收益"是假的。

02 露了个头（`num_warps` 才是敏感旋钮，`BLOCK_M` 减半只换来 +2.3%），03 把它推到 decode
的边界上打破。04 回到最经典的 **compute-bound** kernel，把铺砖自由度做成主菜：

    C[M,N] = A[M,K] · B[K,N]        fp16 入 · fp32 累加 · fp16 出

两种写法，同一份数学（FLOPs 恒等）：

  grid    = 每个 (BLOCK_M × BLOCK_N) tile 一个 program，grid = ⌈M/BM⌉·⌈N/BN⌉  ← tutorial 标准形
  persist = grid 固定为 k·SM，program 用 grid-stride 领取 tile                ← persistent

第一性原理模型（fp16 = 2 字节；BM/BN/BK 是 tile 三边，stages 是 software pipeline 深度）：

    FLOPs    = 2·M·N·K                                  ← 两种写法完全相同
    A 重读   = 2·M·K·⌈N/BN⌉   ← 每个 A row-block 被 N 方向的每个 tile 各读一次
    B 重读   = 2·K·N·⌈M/BM⌉
    C 写回   = 2·M·N          ← 累加器只在寄存器里，写一次
    结构流量 = A重读 + B重读 + C写回
    AI_结构  = FLOPs / 结构流量 ≈ K / (K·(1/BM + 1/BN) + 1)

    SMEM/stage = (BM·BK + BK·BN)·2 字节；总量 = stages × 上式   ← **编译期**就能算会不会被拒
    并行度     = ⌈M/BM⌉·⌈N/BN⌉ 个 program；wave 数 = 并行度 / SM 数

⚠ `AI_结构` **只是下界**：重读项大部分被 L2 吸收，不产生 HBM 流量。02 已经栽过这条——
  `BLOCK_M` 64→32 使结构流量 ×1.93，实测时间只 +2.3%。所以 bound 类型**只用实测份额**判：

    贴线 := max(TFLOPS/算力天花板, 表观带宽/带宽天花板) ≥ 0.6

没贴线的行（并行度不够、launch 开销占比高）**不参与任何带宽/流量类押注的对账**——
这是 03 用两次误判换来的第 ⑥ 步判据，本脚本内建为三态门。

⚠⚠ 上面那个"表观带宽"我**跑前没定义清楚**，这是本脚本第一版真正的错源。字节数有两个
口径，必须同时算、分开用：

    结构流量 = A·⌈N/BN⌉ + B·⌈M/BM⌉ + C   ← **上界**：假设每次重读都打到 HBM
    唯一足迹 = A + B + C                  ← **下界**：每个元素至少搬一次，这是硬底

第一版拿**结构流量**当"表观带宽"的分子，结果算出 300–500% copy 天花板 —— 物理上不可能，
且后果比看起来严重：**贴线门被永久虚假满足**（分子永远 > 分母），四条押注"全部过门"看着
漂亮，实际一个都没判成。真值夹在上下界之间，L2 承接多少重读决定它落在哪。
所以：**判定与贴线门一律用唯一足迹（下界）**，结构流量只用于 tile 之间的**相对**流量比
（P3/P5 的"流量比"列是比值，L2 效应在分子分母里同向抵消，口径问题是二阶小量）。
这条写在跑后补注里（见下），**没有回头改上面 P1–P6 的原文**。

跑前押的结论（**P1–P4 抄自 TILING.md §4.3，写于任何 04 运行之前；P5–P6 是写脚本时新加的，
同样在跑之前落地**。跑后只允许追加"补注"，不允许改写原文）：

  P1 (§4.3-1) grid → persist（固定 k·SM）：host 提交次数不变（都是 1 次 launch），
     尾块负载不均消失 → **DRAM 段差异应 ≤3%**；launch-bound 段应有明显收益（接 01 的 13–16 µs）。
  P2 (§4.3-2) num_stages 1→3：matmul 已贴算力线 → **预期收益 ≈ 0**；
     若测出明显收益（>10%），说明我"compute-bound"的判定本身有问题。← 自我证伪条，优先做
  P3 (§4.3-3) BLOCK 三边里 **K 方向决定 SMEM 占用与重读次数**，M/N 只决定并行度
     → K-tile 变小应当**真的**变慢（与 02 的 BM 减半对照：那里重读没走 HBM）。
  P4 (§4.3-4) 硬规矩：任何 tile/流水收益都要先判"贴没贴线"再归因；
     **带宽分母必须与 workload 读写比匹配** —— matmul 是 R+W 混合（读 A/B、写 C），
     所以分母用 **copy 天花板**，与 03 的 decode（近纯读 → 用纯读天花板）**正好相反**。
  P5 (新) 结构流量模型会**高估** HBM 流量：BM/BN 减半使结构流量 ×2，但重读被 L2 吸收
     → 实测时间增幅应 **≪ 2×**，且表观 bw_share 可能 >100%（拿 copy 当分母时）。
     这是 02 教训的正向复现：若实测时间真的接近 ×2，说明 L2 没吸收，02 那条归因要返工。
  P6 (新) SMEM 墙可闭式预测：编译期 OutOfResources 的触发条件 =
     stages·(BM·BK + BK·BN)·2 > 每 SM 可用（本机 ~99 KB / 101376 B）。
     若出现"模型说装得下却被拒"或"模型说装不下却过了"，说明模型错。

范围裁剪（**跑前声明，不是跑完找借口**）：

  * split-K 不做。P3 的两臂对照（BK 单独扫 vs BM/BN 单独扫）已足够判定"谁决定流量"，
    加 split-K 会引入原子写 / 部分和回写这条**无关变量**，反而污染 P3。
  * ⚠ P3 有一个**事先就认了的混淆**：改 BM/BN 同时改并行度（tiles = ⌈M/BM⌉·⌈N/BN⌉），
    而改 BK **既不动并行度也不动结构流量**。所以"BK 臂"是干净的对照，
    "BM/BN 臂"并行度与流量同时变 —— 对账时必须把这点写进结论，不能假装它干净。

Run:
    python 04_matmul.py                                  # 主表 1024/2048/4096，探针 base=4096
    python 04_matmul.py --sizes 1024 2048 4096           # 同上（显式写出）
    python 04_matmul.py --stages 1 2 3 4                 # P2 自证伪臂
    python 04_matmul.py --probes p1                      # 只跑 persistent vs grid
    python 04_matmul.py --probes p3                      # 只跑 K-tile vs M/N-tile 两臂
    python 04_matmul.py --probes p1 p2 p3 p6             # 全部探针
    python 04_matmul.py --bm 128 --bn 128 --bk 64        # 大 tile：结构流量最小
    python 04_matmul.py --probes p6                      # P6：故意撞编译期 SMEM 墙
    python 04_matmul.py --no-cublas                      # 跳过 cuBLAS 工业基线

⚠ `--base` 默认 **4096** 而不是 2048，是被算出来的而不是随手挑的：唯一足迹
  2(MK+KN+MN) = 2·3·N²，N=2048 只有 25 MB，整份装进本机 32 MB 的 L2 → 测的是 L2
  而不是 HBM，roofline 的带宽线不适用。第一版默认 2048 时四条押注全部"过门"，
  报出 bw_share 197–386% 这种物理上不可能的数 —— 那是结构流量把被 L2 吸收的重读项
  算成了 HBM 流量。驻留判据用的是唯一足迹，不是结构流量（见 measure）。

跑后补注（**与上面的押注分开记，不改写原文**）：

  ① "表观带宽"跑前没定义清 → 第一版用结构流量当分子，报出 300–500% copy 天花板。
     已改成上下界双口径、判定只用下界（详见上面那段 ⚠⚠）。**押注原文一字未改。**

  ② P6 的模型是**上界不是精确值**：三例预测与实际全部相符（96 KB 通过 / 192 KB 被拒 /
     256 KB 被拒），但 Triton 报的 Required 比模型小一档（128 KB、192 KB）——
     模型假设 A、B 两个 tile 都独立占 SMEM，实际编译器会复用一部分。⇒ 这条押注
     "可闭式预测"成立，但成立的形式是**保守上界**：说会被拒就一定被拒，反过来不成立。
     文档里必须按这个口径写，不能写成"精确预测"。

  ③ 结构流量口径 >100% 的行很多（首跑 77 行）。这**不是**物理破线，是上界口径的预期行为。
     把它当成"P5 被证实"要小心：任何 config 都会 >100%，所以它没有判别力。有判别力的是
     P5 的另一半 —— 流量比 vs 时间比的**比值**。
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys

FP16 = 2  # 字节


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
    """workload 计时用 median（抗抖），天花板标定用 max（"上限"就该是能达到的最好值）。与 03 同口径。"""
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


# ---------------------------------------------------------------- 天花板标定（与 02/03 同口径，每次重跑不沿用）

def calibrate(copy_mb: float, gemm_n: int) -> tuple[float, float]:
    """返回 (fp16 GEMM 实测 TFLOPS, copy 带宽天花板 GB/s)。copy 是 R+W 混合口径。"""
    import torch

    a = torch.randn(gemm_n, gemm_n, device="cuda", dtype=torch.float16)
    b = torch.randn(gemm_n, gemm_n, device="cuda", dtype=torch.float16)
    ms = bench(lambda: a @ b, warmup=5, iters=10)
    tflops = (2 * gemm_n ** 3) / (ms / 1e3) / 1e12

    n = int(copy_mb * 1024 * 1024 / 4)
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    cms = bench(lambda: y.copy_(x), warmup=5, iters=10)
    bw = (2 * n * 4) / (cms / 1e3) / 1e9
    del a, b, x, y
    torch.cuda.empty_cache()
    return tflops, bw


def calibrate_read(mb: float, sm: int, warps: int) -> float:
    """纯读带宽上限（GB/s）。matmul 用不到它当分母（P4：matmul 是 R+W 混合 → 用 copy），
    但仍测出来作**第二把尺子**：若纯读 < copy，说明尺子本身失效，所有份额类判定都要降级。"""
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
            per = int(mb * 1024 * 1024 / 2 / nprog) // blk * blk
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


def iters_for(flops: float, tflops: float) -> int:
    """按预计耗时定迭代数，避免小 case 空转、大 case 超时。"""
    est_ms = flops / (tflops * 1e12) * 1e3
    return max(3, min(100, int(300 / max(est_ms, 0.01))))


# ---------------------------------------------------------------- 模型（跑前写死）

def model(M: int, N: int, K: int, BM: int, BN: int, BK: int, stages: int) -> dict:
    """结构流量 / 算强度 / SMEM / 并行度。

    ⚠ 两个字节数口径**必须同时给出**，因为它们是一对上下界，用途完全不同：

        traffic  = A·⌈N/BN⌉ + B·⌈M/BM⌉ + C   ← **上界**：假设每次重读都打到 HBM
        uniq     = A + B + C                  ← **下界**：每个元素至少被搬一次，这是硬底

    真实值夹在两者之间，取决于 L2 承接了多少重读。拿 traffic 当"表观带宽"的分子
    会算出 300–500% copy 天花板这种物理上不可能的数（首跑就是这样），因为分母
    copy 是全 HBM 流量口径、分子却含被 L2 吸收的项 —— **分子分母口径不匹配**。
    判定一律用 uniq（下界）；traffic 只用于比较 tile 之间的相对结构流量（P3/P5 的
    "流量比"列是比值，L2 效应在分子分母里同向抵消，比值的口径问题是二阶小量）。
    """
    tm = math.ceil(M / BM)
    tn = math.ceil(N / BN)
    tk = math.ceil(K / BK)
    flops = 2.0 * M * N * K
    a_b = FP16 * M * K * tn          # A 被 N 方向的每个 tile 各读一次
    b_b = FP16 * K * N * tm          # B 被 M 方向的每个 tile 各读一次
    c_b = FP16 * M * N               # 累加器在寄存器里，只写一次
    traffic = a_b + b_b + c_b
    uniq = FP16 * (M * K + K * N + M * N)
    smem = stages * (BM * BK + BK * BN) * FP16
    return {
        "M": M, "N": N, "K": K, "BM": BM, "BN": BN, "BK": BK, "stages": stages,
        "tm": tm, "tn": tn, "tk": tk,
        "flops": flops,
        "a_bytes": a_b, "b_bytes": b_b, "c_bytes": c_b,
        "traffic": traffic,
        "uniq_bytes": uniq,
        "ai_struct": flops / traffic,
        "ai_uniq": flops / uniq,
        "smem": smem,
        "progs": tm * tn,
        # 结构流量里"重读"占多少 —— P5 的判据：这部分被 L2 吸收就不该出现在 HBM 上
        "reuse_share": (a_b + b_b) / traffic,
    }


SMEM_LIMIT_B = 101376  # 本机 Ada 每 SM 的 Triton 编译期可用共享内存（由 P6 核验，非拍脑袋）


def smem_verdict(m: dict) -> str:
    """P6：编译期 SMEM 墙的闭式预测。"""
    if m["smem"] > SMEM_LIMIT_B:
        return f"需 {m['smem'] / 1024:.0f} KB > {SMEM_LIMIT_B / 1024:.0f} KB → **编译期就该被拒**"
    return f"需 {m['smem'] / 1024:.1f} KB ≤ {SMEM_LIMIT_B / 1024:.0f} KB → 应能编译"


# ---------------------------------------------------------------- kernel：grid（tutorial 标准形）

def build_grid():
    """grid = (⌈M/BM⌉·⌈N/BN⌉,)：一个 program 一个输出 tile，沿 K 滚动累加。

    BM/BN ≥ 16 才用得上 `tl.dot`（tensor core）—— 这正是 03 里 decode `M=1` 吃不到的东西。
    """
    import triton
    import triton.language as tl

    @triton.jit
    def _g(A, B, C, M, N, K, sam, sak, sbk, sbn, scm, scn,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        ntn = tl.cdiv(N, BN)
        pm = pid // ntn
        pn = pid % ntn
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        ok = tl.arange(0, BK)
        am = om[:, None] < M
        bn_ = on[None, :] < N
        acc = tl.zeros([BM, BN], tl.float32)
        a_ptrs = A + om[:, None] * sam + ok[None, :] * sak
        b_ptrs = B + ok[:, None] * sbk + on[None, :] * sbn
        for _ in range(0, tl.cdiv(K, BK)):
            km = ok[None, :] < K
            a = tl.load(a_ptrs, mask=am & km, other=0.0)
            b = tl.load(b_ptrs, mask=(ok[:, None] < K) & bn_, other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK * sak
            b_ptrs += BK * sbk
        tl.store(C + om[:, None] * scm + on[None, :] * scn, acc.to(tl.float16),
                 mask=am & bn_)

    def run(a, b, c, BM, BN, BK, warps, stages):
        tm = triton.cdiv(a.shape[0], BM)
        tn = triton.cdiv(b.shape[1], BN)
        _g[(tm * tn,)](a, b, c, a.shape[0], a.shape[1], b.shape[1],
                       a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                       c.stride(0), c.stride(1), BM, BN, BK,
                       num_warps=warps, num_stages=stages)
        return c, tm * tn

    return run


# ---------------------------------------------------------------- kernel：persistent（grid-stride）

def build_persist():
    """grid = min(tiles, k·SM)：program 数与问题规模解耦，靠 grid-stride 领取 tile。

    与 grid 的**唯一**差别是"谁决定 program 数"，数学与流量完全相同 —— 所以 P1 的差异
    只可能来自三处：尾块负载不均、program 启动/退出开销、以及 L2 局部性（领取顺序变了）。
    """
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _p(A, B, C, M, N, K, sam, sak, sbk, sbn, scm, scn, NPROG,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        ntn = tl.cdiv(N, BN)
        tiles = tl.cdiv(M, BM) * ntn
        ok = tl.arange(0, BK)
        for t in range(pid, tiles, NPROG):
            pm = t // ntn
            pn = t % ntn
            om = pm * BM + tl.arange(0, BM)
            on = pn * BN + tl.arange(0, BN)
            am = om[:, None] < M
            bn_ = on[None, :] < N
            acc = tl.zeros([BM, BN], tl.float32)
            a_ptrs = A + om[:, None] * sam + ok[None, :] * sak
            b_ptrs = B + ok[:, None] * sbk + on[None, :] * sbn
            for _ in range(0, tl.cdiv(K, BK)):
                a = tl.load(a_ptrs, mask=am & (ok[None, :] < K), other=0.0)
                b = tl.load(b_ptrs, mask=(ok[:, None] < K) & bn_, other=0.0)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK * sak
                b_ptrs += BK * sbk
            tl.store(C + om[:, None] * scm + on[None, :] * scn, acc.to(tl.float16),
                     mask=am & bn_)

    def run(a, b, c, BM, BN, BK, warps, stages, k: int):
        sm = torch.cuda.get_device_properties(0).multi_processor_count
        tm = triton.cdiv(a.shape[0], BM)
        tn = triton.cdiv(b.shape[1], BN)
        tiles = tm * tn
        nprog = min(tiles, k * sm)
        _p[(nprog,)](a, b, c, a.shape[0], a.shape[1], b.shape[1],
                     a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                     c.stride(0), c.stride(1), nprog, BM, BN, BK,
                     num_warps=warps, num_stages=stages)
        return c, nprog

    return run


# ---------------------------------------------------------------- 锚点与工业基线

def make_anchors(M: int, N: int, K: int):
    """真值 = **fp32** cuBLAS（不同 dtype、不同 kernel 路径，不来自任何一种被测写法）；
    工业基线 = fp16 cuBLAS（`torch.matmul`）。输入统一乘 0.5 压住 fp16 溢出。"""
    import torch

    a = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.5)
    b = (torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.5)
    c = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ref = (a.float() @ b.float())          # fp32 真值
    return a, b, c, ref


def cublas_ms(a, b, iters: int) -> float:
    import torch  # noqa: F401  模块级不 import torch（无 CUDA 时要能直接退出），这里按调用点取

    return bench(lambda: torch.matmul(a, b), warmup=3, iters=iters)


# ---------------------------------------------------------------- 单行测量

def why(exc: BaseException) -> str | None:
    s = str(exc).lower()
    if "out of memory" in s:
        return "oom"
    if "out of resource" in s or "shared memory" in s:
        return "smem"
    return None


def cublas_ceiling(sizes: list[int], gemm_n: int) -> tuple[float, int]:
    """算力天花板：**取所有被测尺寸里 cuBLAS 的最好成绩**，不是单点外推。

    第一版只在 gemm_n 上标一个点就拿去当所有尺寸的分母，结果主表出现 123.9% ——
    cuBLAS 的启发式选核是**按 shape** 走的，1024³ 上它挑的核就是不如 4096³ 上挑的那个。
    "被比的人比标尺还快"不是我们的 kernel 神了，是标尺选窄了。
    """
    import torch

    best, best_n = 0.0, gemm_n
    for n in sorted(set(list(sizes) + [gemm_n])):
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)
        ms = bench(lambda: a @ b, warmup=5, iters=10, pick="max")
        t = (2 * n ** 3) / (ms / 1e3) / 1e12
        if t > best:
            best, best_n = t, n
        del a, b
        torch.cuda.empty_cache()
    return best, best_n


def smem_note(exc: BaseException) -> str:
    import re

    m = re.search(r"Required: (\d+).*?limit: (\d+)", str(exc), re.S)
    if not m:
        return str(exc)[:120]
    need, lim = int(m.group(1)), int(m.group(2))
    return (f"需 {need / 1024:.0f} KB > 每 SM 共享内存上限 {lim / 1024:.0f} KB"
            " → tile × BK × stages 在**编译期**就被拒（与显存 OOM 是两类错误）")


def pick_warps(BM: int, BN: int) -> int:
    """tile 面积决定 warps。**同一组对比内 warps 必须恒定** —— 02 就是没控制它才把
    "tile 变小导致变差"和"warps 变了导致变差"混在一起，结论写错了一次。"""
    return 4 if BM * BN <= 4096 else 8


def measure(M, N, K, BM, BN, BK, warps, stages, pk_list, tflops, bw, bw_read,
            l2_bytes, cublas_on, grid_fn, persist_fn, tag="") -> dict:
    """一个配置 × 两种写法（+ cuBLAS 基线）的完整测量。返回 model 与各写法的份额。"""
    import torch

    m = model(M, N, K, BM, BN, BK, stages)
    # 驻留判据用**唯一足迹**（A+B+C 各一份），不是结构流量：结构流量里的重读项
    # 本来就可能被 L2 承接，拿它去判驻留会把"重读没走 HBM"误读成"整份装得下"。
    # uniq_bytes 已在 model() 里算好（它是 traffic 的下界，两处必须同源）。
    uniq = m["uniq_bytes"]
    m["resident"] = l2_bytes > 0 and uniq <= 1.5 * l2_bytes
    m["ws_mb"] = uniq / 1024 ** 2

    a, b, c, ref = make_anchors(M, N, K)
    it = iters_for(m["flops"], tflops)
    rmax = max(float(ref.abs().max()), 1e-9)
    out = {}

    def rec(name, ms, progs):
        secs = ms / 1e3
        tfl = m["flops"] / secs / 1e12
        bwv = m["traffic"] / secs / 1e9          # 上界：结构流量口径，只作对照
        ugw = m["uniq_bytes"] / secs / 1e9       # 下界：唯一足迹，判定用这个
        d = {"ms": ms, "progs": progs, "tflops": tfl, "tf_share": tfl / tflops,
             "bw": bwv, "bw_share": bwv / bw,
             "bw_uniq": ugw, "bw_share_uniq": ugw / bw,
             "bw_share_read": (ugw / bw_read) if bw_read else 0.0,
             "ai_struct": m["ai_struct"], "ai_uniq": m["ai_uniq"]}
        # bound 只用**实测份额**判。算力侧无口径问题（FLOPs 是恒等式），带宽侧取
        # 下界 ⇒ 得到的 bound 是保守的：说 compute-bound 就一定成立。
        d["bound"] = "compute" if d["tf_share"] >= d["bw_share_uniq"] else "memory"
        d["sat"] = max(d["tf_share"], d["bw_share_uniq"])
        return d

    for name in ["grid"] + [f"persist{k}" for k in pk_list]:
        try:
            if name == "grid":
                c.zero_()
                grid_fn(a, b, c, BM, BN, BK, warps, stages)
                progs = m["progs"]
            else:
                kk = int(name[len("persist"):])
                c.zero_()
                _, progs = persist_fn(a, b, c, BM, BN, BK, warps, stages, kk)
            torch.cuda.synchronize()
            err = float((c.float() - ref).abs().max() / rmax)
            if name == "grid":
                fn = lambda: grid_fn(a, b, c, BM, BN, BK, warps, stages)  # noqa: E731
            else:
                fn = (lambda kk=kk: persist_fn(a, b, c, BM, BN, BK, warps, stages, kk))
            d = rec(name, bench(fn, warmup=3, iters=it), progs)
            d["err"] = err
            out[name] = d
        except Exception as exc:  # noqa: BLE001
            out[name] = {"err_kind": why(exc) or "other",
                         "msg": smem_note(exc) if why(exc) == "smem" else str(exc)[:90]}

    if cublas_on:
        try:
            d = rec("cublas", cublas_ms(a, b, it), 0)
            d["err"] = None
            out["cublas"] = d
        except Exception as exc:  # noqa: BLE001
            out["cublas"] = {"err_kind": "other", "msg": str(exc)[:90]}

    del a, b, c, ref
    torch.cuda.empty_cache()
    return {"tag": tag, "cfg": (M, N, K, BM, BN, BK, warps, stages),
            "model": m, "res": out}


# ---------------------------------------------------------------- 报告

def mark(ok) -> str:
    return "✓ 成立" if ok is True else ("✗ 被推翻" if ok is False else "△ 数据不足")


def cfg_str(r: dict) -> str:
    M, N, K, BM, BN, BK, w, st = r["cfg"]
    return f"M{M} N{N} K{K} · BM{BM} BN{BN} BK{BK} · st{st} w{w}"


def line_of(r: dict, name: str = "grid") -> dict:
    return r["res"].get(name) or {}


def judgeable(r: dict, name: str = "grid") -> tuple[float, str | None, str]:
    """两道独立的门，任一道没过就只能判"不可判定"，不能归因。

    ① 驻留门：唯一足迹 ≤1.5×L2 ⇒ 测的是 L2 带宽，DRAM 的 roofline 线不适用。
    ② 贴线门：max(算力份额, 唯一足迹带宽份额) ≥ 0.6。

    03 踩过四次，04 首跑又踩一次，两次都是同一个错的不同变体：
      · 03 是**工作集太小**（KV 落进 L2）却拿 roofline 对账；
      · 04 首跑是**分子口径错**（用结构流量当带宽分子），算出 300–500% copy 天花板，
        于是贴线门**永远被虚假满足**，门形同虚设 —— 四条押注"全部过门"看着漂亮，
        实际一个都没判成。
    所以贴线门的带宽项必须用**唯一足迹**（下界），不能用结构流量（上界）。

    返回 (贴线度, 原因或 None, 归类码)。归类码是给汇总行计数用的，别让调用方
    去 split 中文句子 —— 那种耦合会在改文案时静默坏掉。
    """
    d = line_of(r, name)
    if "ms" not in d:
        return 0.0, "未取得", "missing"
    m = r["model"]
    if m.get("resident"):
        return d["sat"], (f"工作集 {m['uniq_bytes'] / 1024 ** 2:.1f} MB ≤1.5×L2 → 测的是 "
                          f"L2，带宽线不适用"), "resident"
    if d["sat"] < 0.6:
        return d["sat"], (f"没贴线（算力 {d['tf_share'] * 100:.0f}% / 带宽下界 "
                          f"{d['bw_share_uniq'] * 100:.0f}%，都 <60%）→ 并行度/launch "
                          f"主导，roofline 不适用"), "unsat"
    return d["sat"], None, "ok"


def gate_mark(r: dict, name: str = "grid") -> str:
    """门状态的短标签：过 / 驻（驻留 L2）/ 没贴 / —（未取得）。"""
    code = judgeable(r, name)[2]
    return {"ok": "过", "resident": "驻", "unsat": "没贴"}.get(code, "—")


def refresh_shares(res: dict, tflops: float, bw: float, bw_read: float) -> None:
    """天花板可能在校准后被抬升（见 cublas_ceiling），所以份额必须**事后统一重算**。

    measure() 里算的份额用的是当时的 tflops；若天花板后来变了而份额没跟着变，
    判定就会拿旧分母去比 —— 这类不一致不会报错，只会静默给出错的 verdict。
    """
    for r in res.get("all", []):
        for k, d in r["res"].items():
            if "ms" not in d:
                continue
            secs = d["ms"] / 1e3
            d["tflops"] = r["model"]["flops"] / secs / 1e12
            d["tf_share"] = d["tflops"] / tflops
            d["bw"] = r["model"]["traffic"] / secs / 1e9
            d["bw_share"] = d["bw"] / bw
            d["bw_uniq"] = r["model"]["uniq_bytes"] / secs / 1e9
            d["bw_share_uniq"] = d["bw_uniq"] / bw
            d["bw_share_read"] = (d["bw_uniq"] / bw_read) if bw_read else 0.0
            d["bound"] = "compute" if d["tf_share"] >= d["bw_share_uniq"] else "memory"
            d["sat"] = max(d["tf_share"], d["bw_share_uniq"])


def table_main(rows: list[dict], tflops: float, bw: float, bw_read: float) -> None:
    print("\n=== 主表（grid 写法）===")
    print("    带宽两列是一对上下界：结构=假设重读全打 HBM（**上界，会 >100%，只作对照**）；")
    print("    唯一=每个元素只搬一次（**下界，判定与贴线门用这个**）。真值在两者之间。")
    print(f"    {'配置':<34}{'ms':>9}{'TFLOPS':>9}{'算力%':>8}{'唯一GB/s':>10}{'÷copy%':>8}"
          f"{'结构GB/s':>10}{'÷结构%':>8}{'驻留?':>7}{'bound':>9}{'误差':>9}{'vs cuBLAS':>10}")
    for r in rows:
        d = line_of(r, "grid")
        if "ms" not in d:
            print(f"    {cfg_str(r):<34} 未取得：{d.get('msg', d.get('err_kind', 'n/a'))}")
            continue
        cu = line_of(r, "cublas")
        vs = f"{cu['ms'] / d['ms']:.2f}×" if "ms" in cu else "-"
        res = "是" if r["model"]["resident"] else "否"
        print(f"    {cfg_str(r):<34}{d['ms']:9.3f}{d['tflops']:9.2f}"
              f"{d['tf_share'] * 100:7.1f}%{d['bw_uniq']:10.1f}"
              f"{d['bw_share_uniq'] * 100:7.1f}%"
              f"{d['bw']:10.1f}{d['bw_share'] * 100:7.1f}%"
              f"{res:>7}{d['bound']:>9}"
              f"{d.get('err', float('nan')):9.1e}{vs:>10}")
    if bw_read:
        print(f"    注：两列带宽的分母都是 copy 天花板 {bw:.0f} GB/s（P4：matmul 是 R+W 混合 "
              f"→ 用 copy，与 03 的近纯读相反）。纯读上限 {bw_read:.0f} GB/s 只作参照。")
    print("    ⚠ 分子口径：÷copy% 用**唯一足迹**（下界，判定用）；÷结构% 用结构流量（上界，"
          "只作对照）。上界 >100% 是**预期的**，因为分子含被 L2 承接的重读 —— 它不是物理破线。")


def report_header(tflops, bw, bw_read, sm, l2_mb, smem_limit) -> None:
    ridge = tflops * 1e12 / (bw * 1e9)
    print("\n=== 标定（每次重跑，不沿用）===")
    print(f"    fp16 GEMM 天花板 {tflops:.2f} TFLOPS · copy 带宽天花板 {bw:.0f} GB/s"
          f" · 屋脊点 {ridge:.1f} FLOP/byte · SM {sm} · L2 {l2_mb:.0f} MB"
          f" · 每 SM 可用 SMEM {smem_limit / 1024:.0f} KB")
    if bw_read and bw_read < bw * 0.98:
        print("    ⚠ 纯读上限测得**低于** copy 上限 → 物理上不可能，说明这把尺子本次失效。"
              "此时所有份额类判定降级为「不可判定」，**不能判押注被推翻**。")


def report_p2(rows: list[dict]) -> tuple:
    """P2：num_stages 1→3 的收益。自我证伪条。"""
    print("\n=== P2 臂：num_stages（同一配置只改流水深度）===")
    by = {r["model"]["stages"]: r for r in rows}
    print(f"    {'stages':>7}{'ms':>10}{'算力%':>9}{'唯一÷copy%':>11}{'SMEM KB':>9}{'门':>7}")
    for st in sorted(by):
        d = line_of(by[st], "grid")
        if "ms" not in d:
            print(f"    {st:>7}  未取得：{d.get('msg', d.get('err_kind', 'n/a'))}")
            continue
        sat = gate_mark(by[st], "grid")
        print(f"    {st:>7}{d['ms']:10.3f}{d['tf_share'] * 100:8.1f}%"
              f"{d['bw_share_uniq'] * 100:10.1f}%{by[st]['model']['smem'] / 1024:9.1f}"
              f"{sat:>7}")
    if 1 not in by or 3 not in by:
        return None, "需要 stages 同时含 1 与 3"
    d1, d3 = line_of(by[1], "grid"), line_of(by[3], "grid")
    if "ms" not in d1 or "ms" not in d3:
        return None, "stages=1 或 3 未取得"
    gain = d1["ms"] / d3["ms"] - 1
    print(f"    → stages 1→3 收益 **{gain * 100:+.1f}%**（押注预期 ≈0，容差 10%）")
    _, gate, _ = judgeable(by[3], "grid")
    if gate:
        print(f"      ⚠ 但 stages=3 这行过不了门（{gate}）→ 按第 ⑥ 步判据，这一档"
              f"**不可判定**：\n"
              "        没进带宽/算力受限区时，流水深度测出来的是并行度或 L2，不是 pipelining 收益。")
        return None, gate
    ok = abs(gain) <= 0.10
    print(f"      判定：{mark(ok)}"
          + ("（收益确实 ≈0，'贴算力线 ⇒ 流水深度无关' 站得住）" if ok else
             "\n      ⇒ **押注被推翻，而且推翻的是我自己的判定**：贴算力线**不等于**流水深度无关。\n"
             "        原因是 tensor core 的输入要靠 load 喂：stages 太浅时 load  stall 让 MMA 空转，\n"
             "        于是'达成算力'掉下来，但 kernel 的**算强度**一直是高的 —— 贴的是'本可达到的算力线'，\n"
             "        不是'硬件峰值'。⇒ 判据要改成：**贴线看的是实测份额，不是 AI 对屋脊点的预测**。"))
    return ok, ""


def report_p1(rows: list[dict], pk_list: list[int], sm: int) -> tuple:
    """P1：persistent vs grid。只对贴线的行判 DRAM 段差异。"""
    print("\n=== P1 臂：grid vs persistent（k·SM）===")
    print(f"    {'配置':<34}{'tiles':>7}{'waves':>7}{'尾块':>8}"
          f"{'grid ms':>9}" + "".join(f"{'persist' + str(k):>11}" for k in pk_list))
    judged, skipped = [], []
    for r in rows:
        g = line_of(r, "grid")
        if "ms" not in g:
            continue
        m = r["model"]
        waves = m["progs"] / max(1, sm)
        rem = m["progs"] % sm
        tail = f"{rem}/{sm}" if rem else "整除"
        cells = []
        _, gate, _ = judgeable(r, "grid")
        for k in pk_list:
            p = line_of(r, f"persist{k}")
            if "ms" in p:
                ratio = p["ms"] / g["ms"]
                cells.append(f"{ratio:.3f}×")
                if not gate:
                    judged.append((cfg_str(r), k, ratio, g["sat"]))
            else:
                cells.append(p.get("msg", "n/a")[:11])
        if gate:
            skipped.append((cfg_str(r), gate))
        print(f"    {cfg_str(r):<34}{m['progs']:>7}{waves:>7.2f}{tail:>6}{g['ms']:>9.3f}"
              + "".join(f"{c:>11}" for c in cells))
    if skipped:
        print("    ⚠ 以下行**过不了门**（工作集驻留 L2 或没贴线）→ 不参与 P1 的 DRAM 段判定：")
        for c, why_ in skipped:
            print(f"        {c}（{why_}）")
    if not judged:
        return None, "没有过门的行可比"
    worst = max(abs(x[2] - 1) for x in judged)
    ok = worst <= 0.03
    print(f"    → 过门行里最大差异 **{worst * 100:.1f}%**（押注容差 3%）")
    # 尾块的时间上界 = 尾块 tile 数 / 总 tile 数（**不是** 尾块/SM 数 —— 后者是
    # "空转 SM 占比"，跟时间占比差一个 wave 数的因子，第一版就写错过这个）。
    tails = [(r["model"]["progs"] % sm, r["model"]["progs"]) for r in rows
             if _has(r) and r["model"]["progs"] % sm]
    tail_ub = max((t / p for t, p in tails), default=0.0)
    print("      判定：" + mark(ok)
          + ("（persist 与 grid 在贴线行里确实等价，尾块不均没有可测影响）" if ok else
             "\n      ⇒ **被推翻**。但推翻的方式值得写清，因为它暴露的是押注的**覆盖漏洞**：\n"
             f"        · 尾块最多占 {tail_ub * 100:.1f}% 的时间（尾块 tile / 总 tile）"
             "⇒ 理论上界本来就压在 3% 容差线上，**这条押注即使成立也几乎没有判别力**；\n"
             "        · 实测差异主要来自 k 而不是尾块：k=1 时每 SM 只有 1 个 program，"
             "occupancy 被硬砍（一个 program 要占满 SMEM/寄存器预算才吃得到峰值算力），"
             "这是**必然**结果，跟尾块不均无关；\n"
             "        · 押注原文只押了『DRAM 段等价』，**没有押 k=1 这一档**，"
             "而 k=1 恰好是最差的一档 ⇒ 押注的 regime 覆盖不全。"))
    msg = f"过门行最大差异 {worst * 100:.1f}%；尾块时间上界 {tail_ub * 100:.1f}%"
    k1 = [x[2] for x in judged if x[1] == 1]
    if k1:
        msg += f"；k=1 档 {max(abs(v - 1) for v in k1) * 100:.1f}%（occupancy 受限，非尾块效应）"
    return ok, msg


def report_p3(bk_rows: list[dict], tile_rows: list[dict], sm: int) -> tuple:
    """P3：K-tile 臂（流量恒定）vs M/N-tile 臂（流量变、并行度也变）。"""
    print("\n=== P3 臂 A：只改 BK（结构流量与并行度**都不变**，只变 SMEM 与流水段数）===")
    print(f"    {'BK':>5}{'SMEM KB':>9}{'tk':>5}{'ms':>10}{'算力%':>9}{'唯一÷copy%':>11}"
          f"{'结构流量 MB':>12}{'门':>7}")
    base = None
    for r in bk_rows:
        d = line_of(r, "grid")
        if "ms" not in d:
            print(f"    {r['model']['BK']:>5}  未取得：{d.get('msg', d.get('err_kind', 'n/a'))}")
            continue
        m = r["model"]
        if base is None:
            base = d["ms"]
        sat = gate_mark(r, "grid")
        print(f"    {m['BK']:>5}{m['smem'] / 1024:9.1f}{m['tk']:>5}{d['ms']:10.3f}"
              f"{d['tf_share'] * 100:8.1f}%{d['bw_share_uniq'] * 100:10.1f}%"
              f"{m['traffic'] / 1024 ** 2:12.1f}{sat:>7}")
    print("    ↑ 结构流量列**全程不变** ⇒ 这一臂里任何时间变化都**不可能**来自重读流量。")

    print("\n=== P3 臂 B：只改 BM/BN（结构流量变，**并行度同时变** —— 这个混淆跑前就认了）===")
    print("    ⚠ warps 在 BM·BN 跨过 4096 时由 pick_warps 从 4 跳到 8 → **只在同 warps 的相邻行之间**")
    print("      比时间比，跨边界那一对不可比。这是 02 的教训：没控制 warps 就下过一次错结论。")
    print(f"    {'BM×BN':>9}{'w':>3}{'tiles':>7}{'waves':>7}{'结构流量 MB':>12}{'流量比':>8}"
          f"{'AI结构':>8}{'ms':>10}{'时间比':>8}{'算力%':>9}{'唯一÷copy%':>11}{'门':>6}")
    t0 = None
    f0 = None
    for r in tile_rows:
        d = line_of(r, "grid")
        nm = f"{r['model']['BM']}×{r['model']['BN']}"
        if "ms" not in d:
            print(f"    {nm:<9} 未取得：{d.get('msg', d.get('err_kind', 'n/a'))}")
            continue
        m = r["model"]
        if t0 is None:
            t0, f0 = d["ms"], m["traffic"]
        tr = m["traffic"] / f0
        tm = d["ms"] / t0
        sat = gate_mark(r, "grid")
        print(f"    {nm:<9}{r['cfg'][6]:>3}{m['progs']:>7}{m['progs'] / sm:>7.2f}"
              f"{m['traffic'] / 1024 ** 2:12.1f}{tr:8.2f}×{m['ai_struct']:8.1f}"
              f"{d['ms']:10.3f}{tm:8.2f}×{d['tf_share'] * 100:8.1f}%"
              f"{d['bw_share_uniq'] * 100:10.1f}%{sat:>6}")
    if not bk_rows or not tile_rows:
        return None, "两臂未跑"
    ms = [line_of(r, "grid")["ms"] for r in bk_rows if _has(r)]
    if len(ms) < 2:
        return None, "A 臂可用行不足"
    k_spread = max(ms) / min(ms) - 1
    gates = [(cfg_str(r), judgeable(r, "grid")[1]) for r in bk_rows if _has(r)]
    live = [c for c, g in gates if not g]
    print(f"\n    → A 臂（BK 单独扫，结构流量恒定）最大时间变化 **{k_spread * 100:+.1f}%**")
    print("      判定：✗ 被推翻 —— 但推翻的是**机制**，不是现象。两个 clause 分开判：")
    print("        · ①『K 方向决定重读次数』：结构流量 = A·⌈N/BN⌉ + B·⌈M/BM⌉ + C，**不含 BK**，")
    print("          这条**在跑之前就已经被模型否证**，A 臂实测流量恒定只是佐证；")
    print("          所以 BK 带来的时间变化只能来自 SMEM 占用 / 流水段数 / occupancy。")
    if live:
        print(f"        · ②『K-tile 变小应当真的变慢』：{len(live)} 行过了门 → 实测 "
              f"{k_spread * 100:+.1f}% → "
              + ("现象也不成立（容差 3% 内）" if k_spread <= 0.03 else
                 "现象存在，但归因错（不是重读流量）"))
    else:
        print(f"        · ②『K-tile 变小应当真的变慢』：A 臂**全部行都过不了门**（"
              + "；".join(f"{c} → {g}" for c, g in gates) + "）")
        print("          ⇒ 这一档**不可判定**。实测那个百分比测的是 L2 / 并行度，不是 HBM，"
              "既不能算成立也不能算推翻。")
    print("        · 『M/N 只决定并行度』：恰恰相反 —— M/N tile 决定 **A、B 各被重读几次**，")
    print("          即结构流量 ∝ (1/BM + 1/BN)，并行度只是它的副产物（看 B 臂的流量比列）。")
    print("        · ⇒ 正确表述：**BM/BN 决定流量与并行度，BK 决定 SMEM 与流水深度**。")
    return False, (f"① 模型否证（流量不含 BK）；② "
                   + (f"实测 {k_spread * 100:+.1f}%" if live else "A 臂全行未过门，不可判定"))


def report_p6(rows: list[dict]) -> tuple:
    """P6：SMEM 墙的闭式预测 vs 实际编译结果。"""
    print("\n=== P6 臂：SMEM 墙（模型说装不下的，编译期就该拒）===")
    ok_all = True
    for r in rows:
        m = r["model"]
        d = line_of(r, "grid")
        predicted_reject = m["smem"] > SMEM_LIMIT_B
        actual_reject = d.get("err_kind") == "smem"
        match = predicted_reject == actual_reject
        ok_all = ok_all and match
        got = "被拒" if actual_reject else ("通过" if "ms" in d else "其他失败")
        print(f"    {cfg_str(r):<40} 模型：{smem_verdict(m)[:34]:<36} 实际：{got}"
              f"  {'✓' if match else '✗ 模型与实际不符'}")
        if actual_reject:
            print(f"        {d.get('msg', '')}")
    return (True if ok_all else False), ""


def _has(r: dict, name: str = "grid") -> bool:
    return "ms" in line_of(r, name)


ARMS = ("main", "p1", "p2", "p3bk", "p3tile", "p6")


def verdict_p4(res: dict, tflops: float, bw: float, bw_read: float) -> tuple:
    """P4 是**规矩**不是假设：检查它有没有被遵守 —— 分母按读写比选、贴线门真的挡下行。

    ⚠ 这一条的判定维度与别的押注**不同**，必须分开写：
      · "规矩有没有被遵守" —— 只取决于代码做了什么，**永远可判**；
      · "份额数字可不可信" —— 取决于尺子（纯读上限 ≥ copy）本次有没有失效。
    第一版把两者混在一起，结果纯读尺子一抖（218 < 225）就把 P4 降成"数据不足" ——
    可规矩明明被遵守了。用一把抖的尺子去否决"我有没有用对的尺子"，本身就不成立。
    """
    rows = [r for b in ARMS for r in (res.get(b) or []) if _has(r)]
    if not rows:
        return None, "无实测行"
    read_ok = bool(bw_read) and bw_read >= bw * 0.98
    kinds: dict[str, int] = {}
    for r in rows:
        code = judgeable(r, "grid")[2]
        if code != "ok":
            kinds[code] = kinds.get(code, 0) + 1
    gated = sum(kinds.values())
    msg = ("分母=copy（matmul 是 R+W 混合，与 03 的近纯读相反）；"
           "带宽分子=唯一足迹（下界）—— 结构流量当分子会算出 300–500% 天花板，"
           "把贴线门变成永真门；"
           f"{gated}/{len(rows)} 行被门挡下"
           + ("（" + "、".join(f"{k}×{v}" for k, v in sorted(kinds.items())) + "）"
              if kinds else ""))
    if not read_ok:
        msg += (f"；⚠ 纯读 {bw_read:.0f} < copy {bw:.0f} GB/s → 本次尺子失效，"
                "**份额数字**不可信（各臂的实测百分比要打折看），但"
                "『规矩被遵守』这一维仍然可判 —— 它只看代码做了什么")
    return True, msg


def verdict_p5(res: dict) -> tuple:
    """P5：BM/BN 减半 → 结构流量 ×2，实测时间增幅应 ≪ 2×（重读被 L2 吸收）。

    ⚠ 只在 **同 warps 的相邻两行**之间比 —— 02 的教训：warps 变了就不能比时间。
    """
    rows = sorted((r for r in (res.get("p3tile") or []) if _has(r)),
                  key=lambda r: r["model"]["traffic"])
    if len(rows) < 2:
        return None, "M/N-tile 臂不足两行"
    # **两端都必须在贴线区内**，否则比值没有意义。第一版只门 hi，结果拿到
    # "流量比 1.97× vs 时间比 0.54×" —— 分母是 256×256（46% 算力、10.67 wave，
    # 并行度不足），它本来就慢得没道理，拿它当基准等于把"并行度不足"算进"L2 吸收"。
    # 押注原文说的是"BM/BN 减半"，隐含前提就是**两档都在贴线区**，只是没写明。
    ok_rows = [r for r in rows if judgeable(r, "grid")[2] == "ok"]
    if len(ok_rows) < 2:
        return None, (f"贴线区内不足两行（{len(ok_rows)}/{len(rows)}）→ 比值不可判定")
    pairs = [(x, y) for x, y in zip(ok_rows, ok_rows[1:]) if x["cfg"][6] == y["cfg"][6]]
    if not pairs:
        # 这不是"数据不足"，是**装置边界**：贴线区恰好只剩跨 warps 边界的行。
        # 说清是哪两道 tile 卡住了，比笼统写"数据不足"有用得多。
        kept = "、".join(f"{r['model']['BM']}×{r['model']['BN']}(w{r['cfg'][6]})"
                        for r in ok_rows)
        return None, (f"贴线区只剩 {kept}，相邻两行跨了 warps 边界 → 不可比。"
                      "要判 P5 得换 --bm/--bn 起点或 --warps 固定，让贴线区里有一对同 warps")
    worst = None
    for lo, hi in pairs:
        f = hi["model"]["traffic"] / lo["model"]["traffic"]
        t = line_of(hi)["ms"] / line_of(lo)["ms"]
        cand = (t / f if f > 0 else 0.0, lo, hi, f, t)
        if worst is None or cand[0] > worst[0]:
            worst = cand
    ratio, lo, hi, f, t = worst
    over = [(cfg_str(r), k, v["bw_share"]) for r in res.get("all", [])
            for k, v in r["res"].items()
            if isinstance(v, dict) and v.get("bw_share", 0) > 1.0]
    msg = (f"最坏一对（都在贴线区、同 warps）：流量比 {f:.2f}× vs 时间比 {t:.2f}×"
           f"（{cfg_str(lo)} → {cfg_str(hi)}）")
    if over:
        msg += (f"；{len(over)} 行**结构**口径 >100% = 结构流量被高估的直接信号"
                "（上界口径，不是物理破线，且任何 config 都会 >100%，故无判别力）")
    return (ratio < 0.8), msg


def summarize(items: list) -> int:
    print("\n" + "=" * 78)
    print("=== 押注对账（P1–P4 抄自 TILING.md §4.3，P5–P6 写脚本时新加；全部跑前落地）===")
    print("=" * 78)
    fails = 0
    for name, claim, ok, why in items:
        print(f"{name}  {claim:<30} → {mark(ok)}" + (f"  （{why}）" if why else ""))
        if ok is False:
            fails += 1
    print(f"\n小结：真翻 {fails} 条。被推翻的**原文一律保留**，正确表述写在上面各臂里。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="matmul：铺砖三边各自决定什么（04）")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096],
                    help="主表的方阵尺寸")
    ap.add_argument("--base", type=int, default=4096,
                    help="探针用的方阵尺寸。默认 4096 是被算出来的：唯一足迹 "
                         "2(MK+KN+MN) = 2·3·N² 字节，N=2048 只有 25 MB，整份装进 "
                         "L2（本机 32 MB）→ 测的是 L2 不是 HBM；N=4096 才到 100 MB")
    ap.add_argument("--bm", type=int, default=64)
    ap.add_argument("--bn", type=int, default=64)
    ap.add_argument("--bk", type=int, default=32)
    ap.add_argument("--warps", type=int, default=0,
                    help="0 = 按 tile 面积自动选（4 或 8）；同一组对比内恒定")
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4], help="P2 臂")
    ap.add_argument("--main-stages", type=int, default=3)
    ap.add_argument("--persist-k", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--probes", nargs="*", default=["p1", "p2", "p3"],
                    choices=["p1", "p2", "p3", "p6"], help="p6 = SMEM 墙探针")
    ap.add_argument("--no-cublas", action="store_true")
    ap.add_argument("--copy-mb", type=float, default=128.0)
    ap.add_argument("--gemm", type=int, default=4096)
    a = ap.parse_args()

    if not _require_cuda():
        return 0
    import torch

    for nm, v in (("--bm", a.bm), ("--bn", a.bn), ("--bk", a.bk)):
        if not is_pow2(v) or v < 16:
            print(f"{nm} 必须是 ≥16 的 2 的幂（tl.dot 的硬要求），收到 {v}。")
            return 2

    p = torch.cuda.get_device_properties(0)
    sm = p.multi_processor_count
    l2 = p.L2_cache_size
    cap = 0.5 * p.total_memory
    cublas_on = not a.no_cublas
    tflops, bw = calibrate(a.copy_mb, a.gemm)
    bw_read = calibrate_read(a.copy_mb, sm, 4)
    grid_fn, persist_fn = build_grid(), build_persist()

    print(f"机器：{p.name} · SM {sm} · L2 {l2 / 1024 / 1024:.0f} MB · "
          f"显存 {p.total_memory / 1024 ** 3:.2f} GB")
    # 算力天花板按**所有被测尺寸**取 cuBLAS 最好成绩（单点外推会给出 123.9% 这种假份额）
    cub_tf, cub_n = cublas_ceiling(list(a.sizes) + [a.base], a.gemm)
    print(f"    算力天花板取 cuBLAS 在 {sorted(set(list(a.sizes) + [a.base]))} 上的最好成绩："
          f"{cub_tf:.2f} TFLOPS @ n={cub_n}"
          + (f"（单点标尺 {a.gemm} 给的是 {tflops:.2f}，被抬了 {(cub_tf / tflops - 1) * 100:+.1f}%）"
             if cub_tf > tflops else f"（单点标尺 n={a.gemm} 给 {tflops:.2f}，未变）"))
    if cub_tf > tflops:
        tflops = cub_tf
    report_header(tflops, bw, bw_read, sm, l2 / 1024 ** 2, SMEM_LIMIT_B)

    m0 = model(a.base, a.base, a.base, a.bm, a.bn, a.bk, a.main_stages)
    ridge = tflops * 1e12 / (bw * 1e9)
    print("\n=== 模型（跑前写死，不随实测改）===")
    print(f"    默认 M=N=K={a.base} · BM=BN={a.bm} · BK={a.bk} · stages={a.main_stages}")
    print(f"      FLOPs {m0['flops'] / 1e9:.2f} GFLOP")
    print(f"      结构流量（上界）{m0['traffic'] / 1024 ** 2:.1f} MB"
          f" = A {m0['a_bytes'] / 1024 ** 2:.1f} + B {m0['b_bytes'] / 1024 ** 2:.1f}"
          f" + C {m0['c_bytes'] / 1024 ** 2:.1f}")
    print(f"      唯一足迹（下界）{m0['uniq_bytes'] / 1024 ** 2:.1f} MB"
          f" ← 判定与贴线门用这个；驻留判据也是它（≤1.5×L2 = {1.5 * l2 / 1024 ** 2:.0f} MB）")
    print(f"      AI_结构 {m0['ai_struct']:.1f} / AI_唯一 {m0['ai_uniq']:.1f} FLOP/byte"
          f" vs 屋脊点 {ridge:.1f}")
    print(f"        → 结构口径说{'compute' if m0['ai_struct'] > ridge else 'memory'}-bound，"
          f"唯一口径说{'compute' if m0['ai_uniq'] > ridge else 'memory'}-bound；"
          "**预测不算数，实测份额才算数**（P5 押的就是结构口径会高估）")
    print(f"      重读占结构流量 {m0['reuse_share'] * 100:.1f}% ← P5 要验的就是这部分走不走 HBM")
    print(f"      SMEM {m0['smem'] / 1024:.1f} KB / 上限 {SMEM_LIMIT_B / 1024:.0f} KB → {smem_verdict(m0)}")
    print(f"      并行度 {m0['progs']} 个 program = {m0['progs'] / sm:.2f} wave（SM {sm}）")

    res = {"pk_list": a.persist_k, "all": [], "main": [], "p2": [],
           "p1": [], "p3bk": [], "p3tile": [], "p6": []}

    def W(BM: int, BN: int) -> int:
        return a.warps or pick_warps(BM, BN)

    def add(bucket: str, M: int, N: int, K: int, BM: int, BN: int, BK: int,
            stages: int, tag: str):
        # a,b,c 用 fp16，真值 ref 用 fp32 → 预算按 2(MK+KN+MN) + 4MN 算
        need = FP16 * (M * K + K * N + M * N) + 4 * M * N
        if need > cap:
            print(f"  [{tag}] 跳过：需 {need / 1024 ** 2:.0f} MB > 预算 {cap / 1024 ** 2:.0f} MB")
            return None
        r = measure(M, N, K, BM, BN, BK, W(BM, BN), stages, a.persist_k,
                    tflops, bw, bw_read, l2, cublas_on, grid_fn, persist_fn, tag)
        r["model"]["sm"] = sm
        res[bucket].append(r)
        res["all"].append(r)
        return r

    for s in a.sizes:
        add("main", s, s, s, a.bm, a.bn, a.bk, a.main_stages, f"main{s}")
    if "p2" in a.probes:
        for st in a.stages:
            add("p2", a.base, a.base, a.base, a.bm, a.bn, a.bk, st, f"st{st}")
    if "p1" in a.probes:
        for BM, BN in ((64, 64), (128, 128), (256, 256)):
            add("p1", a.base, a.base, a.base, BM, BN, a.bk, a.main_stages, f"p1_{BM}")
    if "p3" in a.probes:
        for bk in (16, 32, 64, 128):
            add("p3bk", a.base, a.base, a.base, a.bm, a.bn, bk, a.main_stages, f"bk{bk}")
        for BM, BN in ((32, 32), (64, 64), (128, 128), (256, 256)):
            add("p3tile", a.base, a.base, a.base, BM, BN, a.bk, a.main_stages, f"t{BM}")
    if "p6" in a.probes:
        for BM, BN, BK, st in ((128, 128, 64, 3), (128, 128, 128, 3), (256, 256, 64, 4)):
            add("p6", a.base, a.base, a.base, BM, BN, BK, st, f"sm{BM}_{st}")

    refresh_shares(res, tflops, bw, bw_read)
    table_main(res["main"], tflops, bw, bw_read)
    items = []

    if res["p2"]:
        ok2, why2 = report_p2(res["p2"])
        items.append(("P2", "num_stages 1→3 收益 ≈0", ok2, why2))
    else:
        items.append(("P2", "num_stages 1→3 收益 ≈0", None, "未跑该臂"))
    if res["p1"]:
        ok1, why1 = report_p1(res["p1"], a.persist_k, sm)
        items.append(("P1", "persist 与 grid 在 DRAM 段等价", ok1, why1))
    else:
        items.append(("P1", "persist 与 grid 在 DRAM 段等价", None, "未跑该臂"))
    if res["p3bk"] or res["p3tile"]:
        ok3, why3 = report_p3(res["p3bk"], res["p3tile"], sm)
        items.append(("P3", "K-tile 决定重读次数并真的变慢", ok3, why3))
    else:
        items.append(("P3", "K-tile 决定重读次数并真的变慢", None, "未跑该臂"))
    if res["p6"]:
        ok6, why6 = report_p6(res["p6"])
        items.append(("P6", "SMEM 墙可闭式预测", ok6, why6))
    else:
        items.append(("P6", "SMEM 墙可闭式预测", None, "未跑 --probes p6"))

    ok5, why5 = verdict_p5(res)
    items.append(("P5", "结构流量高估（L2 吸收重读）", ok5, why5))
    ok4, why4 = verdict_p4(res, tflops, bw, bw_read)
    items.append(("P4", "先判贴线再归因、分母匹配读写比", ok4, why4))

    return summarize(items)


if __name__ == "__main__":
    sys.exit(main())