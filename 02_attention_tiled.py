#!/usr/bin/env python3
"""Triton lab 02 — attention：同样的 FLOPs，差别只在 S 有没有落到 HBM。

对照两种写法：

  naive = 三个 kernel：QKᵀ → 两趟 softmax → PV，中间 S / P **物化到 HBM**
  flash = 一个 kernel：按 K/V 块滚动，在线 softmax，S / P **只存在于寄存器**

两者 FLOPs 完全相同（4·T·N²·D，T=B·H），所以这不是"算得少"，是"搬得少"。
本脚本先按 roofline 算出预测时间，再实测对账。

第一性原理模型（fp16，元素数）：

    naive  = 4·T·N·D  +  5·T·N²      ← Q,K,V,O 各一次 + S 写/读/读、P 写/读
             └ Nd 项 ┘   └ N² 项 ┘      （两趟 softmax 使 S 被读两次）
    flash  = 2·T·N·D  +  2·T·N²·D/BM  ← Q 读、O 写 + 每个 Q 块重读全部 K/V
             └ Nd 项 ┘   └─ 重读项 ┘     （重读通常被 L2 吸收 → 下限 2·T·N·D）

⇒ 关键推论（可验证，跑前写下）：

    算强度 AI = FLOPs / bytes：
      naive  N≫D 时 → 2D/5，**与 N 无关**（被 N² 物化钉死）→ 永远 memory-bound
      flash  N≫D 时 → 逼近 D（含重读）或 N/2（L2 吸收）→ **随 N 变 compute-bound**

    峰值显存：naive Θ(T·N²)，flash Θ(T·N·D) —— 这才是 flash 的真正卖点，
    N 大了 naive 直接 OOM，不是"慢一点"。

跑前押的结论 vs 4060 Laptop 实测（两条被推翻，留着别抹）：

    ✓ naive 全程 memory-bound、flash 顶在算力线、N=8192 naive OOM 而 flash 正常 —— 成立
    ✗ 押了"倍数随 N 一直变大"。实际**饱和**：naive 贴带宽线、flash 贴算力线，
      稳态比值只能是 ridge/AI_naive = ridge/(2D/5)。实测 4.00× vs 闭式 3.99×（跨 5 次运行 −3%～+6%）。
    ✗ 押了"拿结构 AI 对屋脊点判 regime"。结构流量含 N² 物化与 K/V 重读，这部分被
      L2 吃掉（表观带宽 >100% 就是它失真的信号）→ regime 只能用**实测份额**判。

Run:
    python 02_attention_tiled.py
    python 02_attention_tiled.py --sizes 256 1024 4096 8192   # 8192 预期 naive OOM
    python 02_attention_tiled.py --heads 32 --dim 64 --block 64
    python 02_attention_tiled.py --dim 32                     # 验稳态倍数 ∝ 1/D
    python 02_attention_tiled.py --dim 128 --block 128        # 撞每 SM 99 KB 片上共享内存上限
    python 02_attention_tiled.py --sdpa-bench                 # 加 PyTorch 官方实现作工业基线
"""
from __future__ import annotations

import argparse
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


def bench(fn, warmup: int = 3, iters: int = 20, groups: int = 3) -> float:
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
    return statistics.median(res)


# ---------------------------------------------------------------- 天花板标定

def calibrate(copy_mb: float, gemm_n: int) -> tuple[float, float]:
    """返回 (fp16 GEMM 实测 TFLOPS, 实测 DRAM 带宽 GB/s)。roofline 的两条边。"""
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


# ---------------------------------------------------------------- naive 三件套

def build_naive():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _qk(Q, K, S, N, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, scale):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        off_t = tl.program_id(2)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_d = tl.arange(0, D)
        base_q = off_t * N * D
        base_s = off_t * N * N
        q = tl.load(Q + base_q + offs_m[:, None] * D + offs_d[None, :],
                    mask=offs_m[:, None] < N, other=0.0)
        k = tl.load(K + base_q + offs_n[:, None] * D + offs_d[None, :],
                    mask=offs_n[:, None] < N, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        tl.store(S + base_s + offs_m[:, None] * N + offs_n[None, :], s.to(tl.float16),
                 mask=(offs_m[:, None] < N) & (offs_n[None, :] < N))

    @triton.jit
    def _softmax(S, P, N, BM: tl.constexpr, BN: tl.constexpr):
        """两趟：第一趟求 max 与 sumexp（读 S），第二趟归一化（再读 S、写 P）。"""
        pid_m = tl.program_id(0)
        off_t = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        base = off_t * N * N
        m = tl.full([BM], float("-inf"), tl.float32)
        l = tl.zeros([BM], tl.float32)
        for start in range(0, N, BN):
            offs_n = start + tl.arange(0, BN)
            mk = (offs_m[:, None] < N) & (offs_n[None, :] < N)
            x = tl.load(S + base + offs_m[:, None] * N + offs_n[None, :],
                        mask=mk, other=float("-inf")).to(tl.float32)
            m_new = tl.maximum(m, tl.max(x, 1))
            l = l * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new[:, None]), 1)
            m = m_new
        inv = 1.0 / l
        for start in range(0, N, BN):
            offs_n = start + tl.arange(0, BN)
            mk = (offs_m[:, None] < N) & (offs_n[None, :] < N)
            x = tl.load(S + base + offs_m[:, None] * N + offs_n[None, :],
                        mask=mk, other=float("-inf")).to(tl.float32)
            p = tl.exp(x - m[:, None]) * inv[:, None]
            tl.store(P + base + offs_m[:, None] * N + offs_n[None, :], p.to(tl.float16),
                     mask=mk)

    @triton.jit
    def _pv(P, V, O, N, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        pid_m = tl.program_id(0)
        off_t = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        base_p = off_t * N * N
        base_v = off_t * N * D
        acc = tl.zeros([BM, D], tl.float32)
        for start in range(0, N, BN):
            offs_n = start + tl.arange(0, BN)
            p = tl.load(P + base_p + offs_m[:, None] * N + offs_n[None, :],
                        mask=(offs_m[:, None] < N) & (offs_n[None, :] < N), other=0.0)
            v = tl.load(V + base_v + offs_n[:, None] * D + offs_d[None, :],
                        mask=offs_n[:, None] < N, other=0.0)
            acc += tl.dot(p, v)
        tl.store(O + base_v + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.float16),
                 mask=offs_m[:, None] < N)

    def run(Q, K, V, BM, BN, warps):
        T, N, D = Q.shape
        scale = 1.0 / (D ** 0.5)
        S = torch.empty((T, N, N), device=Q.device, dtype=torch.float16)
        P = torch.empty_like(S)
        O = torch.empty_like(Q)
        _qk[(triton.cdiv(N, BM), triton.cdiv(N, BN), T)](Q, K, S, N, D, BM, BN, scale,
                                                         num_warps=warps)
        _softmax[(triton.cdiv(N, BM), T)](S, P, N, BM, BN, num_warps=warps)
        _pv[(triton.cdiv(N, BM), T)](P, V, O, N, D, BM, BN, num_warps=warps)
        return O, S, P  # S/P 返回以便测峰值，不然会被释放

    return run


# ---------------------------------------------------------------- flash 一个 kernel

def build_flash():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _flash(Q, K, V, O, N, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, scale):
        pid_m = tl.program_id(0)
        off_t = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        base_q = off_t * N * D
        q = tl.load(Q + base_q + offs_m[:, None] * D + offs_d[None, :],
                    mask=offs_m[:, None] < N, other=0.0)
        m_i = tl.full([BM], float("-inf"), tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        acc = tl.zeros([BM, D], tl.float32)
        for start in range(0, N, BN):
            offs_n = start + tl.arange(0, BN)
            kmask = offs_n[:, None] < N
            k = tl.load(K + base_q + offs_n[:, None] * D + offs_d[None, :],
                        mask=kmask, other=0.0)
            s = tl.dot(q, tl.trans(k)) * scale
            s = tl.where((offs_n < N)[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(V + base_q + offs_n[:, None] * D + offs_d[None, :],
                        mask=kmask, other=0.0)
            acc = acc + tl.dot(p.to(tl.float16), v)
            m_i = m_new
        acc = acc / l_i[:, None]
        tl.store(O + base_q + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.float16),
                 mask=offs_m[:, None] < N)

    def run(Q, K, V, BM, BN, warps):
        T, N, D = Q.shape
        scale = 1.0 / (D ** 0.5)
        O = torch.empty_like(Q)
        _flash[(triton.cdiv(N, BM), T)](Q, K, V, O, N, D, BM, BN, scale, num_warps=warps)
        return O

    return run


# ---------------------------------------------------------------- 模型

def model(T: int, N: int, D: int, BM: int) -> dict:
    flops = 4.0 * T * N * N * D                       # 两次 matmul × 2 flops/MAC
    naive_el = 4 * T * N * D + 5 * T * N * N          # 含两趟 softmax 对 S 的二次读
    flash_el = 2 * T * N * D + 2 * T * N * N * D / BM  # 含 K/V 重读
    flash_floor = 2 * T * N * D                        # 重读全命中 L2 的下限
    return dict(
        flops=flops,
        naive_bytes=naive_el * FP16_BYTES,
        flash_bytes=flash_el * FP16_BYTES,
        flash_floor_bytes=flash_floor * FP16_BYTES,
        ai_naive=flops / (naive_el * FP16_BYTES),
        ai_flash=flops / (flash_el * FP16_BYTES),
        ai_flash_l2=flops / (flash_floor * FP16_BYTES),
        naive_peak_bytes=(2 * T * N * N * FP16_BYTES),   # S + P
        flash_peak_bytes=(T * N * D * FP16_BYTES),       # O
    )


def iters_for(flops: float) -> int:
    est_ms = flops / 1e12 * 1e3 / 8.0  # 粗略按 8 TFLOPS 估
    return max(3, min(100, int(400 / max(est_ms, 0.5))))


def smem_note(exc: BaseException) -> str:
    """把 Triton 的 OutOfResources 翻成人话：这是**片上 SMEM 卡 tile 尺寸**，与显存 OOM 两回事。"""
    import re

    s = str(exc).strip()
    mt = re.search(r"Required: (\d+).*?limit: (\d+)", s, re.S)
    if mt:
        need, lim = int(mt.group(1)), int(mt.group(2))
        return (f"需 {need / 1024:.0f} KB > 每 SM 共享内存上限 {lim / 1024:.0f} KB "
                f"→ tile × head_dim 在**编译期**就被拒，不是跑起来才没内存")
    return s.splitlines()[0][:110]


def row_for(N: int, T: int, D: int, BM: int, warps: int,
            naive_run, flash_run, tflops: float, bw: float, sdpa_bench: bool = False) -> dict | None:
    """跑一个规模：测时间、测峰值显存、三方对拍。naive OOM 是**预期结果**，不算失败。"""
    import torch

    m = model(T, N, D, BM)
    it = iters_for(m["flops"])
    scale = 1.0 / (D ** 0.5)
    Q = torch.randn(T, N, D, device="cuda", dtype=torch.float16)
    K = torch.randn(T, N, D, device="cuda", dtype=torch.float16)
    V = torch.randn(T, N, D, device="cuda", dtype=torch.float16)

    out = dict(N=N, t_naive=None, t_flash=None, t_sdpa=None, m=m, oom=False, resource=None,
               ok=None, d_naive=None, d_flash=None,
               peak_naive=None, peak_flash=None)

    def why(exc: BaseException) -> str | None:
        s = str(exc).lower()
        if "out of memory" in s:
            return "oom"
        if "out of resource" in s:
            return "smem"
        return None

    # --- naive（先建输出，再单独测峰值，S/P 会被 iters 次复用）
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        o_naive, S, P = naive_run(Q, K, V, BM, BM, warps)
        out["peak_naive"] = (torch.cuda.max_memory_allocated() - base) / 1024 / 1024
        out["t_naive"] = bench(lambda: naive_run(Q, K, V, BM, BM, warps), iters=it)
        del S, P
    except Exception as exc:
        k = why(exc)
        if k is None:
            raise
        if k == "smem":
            out["resource"] = "naive " + smem_note(exc)
            print(f"  naive 编译期就被拒（片上 SMEM）：{smem_note(exc)}")
        else:
            out["oom"] = True
            print(f"  naive 跑不动：S+P 需 {m['naive_peak_bytes']/1024**3:.2f} GB → OOM（这正是结论）")
        torch.cuda.empty_cache()

    # --- flash
    try:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        o_flash = flash_run(Q, K, V, BM, BM, warps)
        out["peak_flash"] = (torch.cuda.max_memory_allocated() - base) / 1024 / 1024
        out["t_flash"] = bench(lambda: flash_run(Q, K, V, BM, BM, warps), iters=it)
    except Exception as exc:
        k = why(exc)
        if k is None:
            raise
        if k == "smem":
            out["resource"] = (out["resource"] or "") + " | flash " + smem_note(exc)
            print(f"  flash 编译期就被拒（片上 SMEM）：{smem_note(exc)}")
        else:
            print("  flash 也 OOM 了——把 --heads 调小")
        del Q, K, V
        torch.cuda.empty_cache()
        return out

    # --- 正确性：三层锚点，互不循环
    #   eager  显式 materialize S（fp32 真值，自己也 O(N²)，故**分块**算以免抢显存）
    #   SDPA   PyTorch 自带 flash/efficient 后端，第三方独立实现，全规模可用
    # 注意 SDPA 传 3D 会退回 math 后端并 fp32 物化 N² → 必须给 4D 才走 flash kernel
    torch.cuda.empty_cache()
    try:
        ref = torch.nn.functional.scaled_dot_product_attention(
            Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0), scale=scale).squeeze(0)
        out["d_flash"] = float((o_flash.float() - ref.float()).abs().max())
        if sdpa_bench:  # 工业基线：我这版 flash 相对 PyTorch 官方实现差多少
            out["t_sdpa"] = bench(
                lambda: torch.nn.functional.scaled_dot_product_attention(
                    Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0), scale=scale), iters=it)
    except RuntimeError as exc:
        if why(exc) != "oom":
            raise
        print("  SDPA 参照也 OOM（它自己退回了 materialize 路径）→ 本规模只留 naive/flash 互校")
    if out["t_naive"]:
        outs = []
        for i in range(0, T, 2):  # 每次两个头，峰值 = 2·N²·fp32·2 ≈ 可控
            q, k, v = Q[i:i + 2].float(), K[i:i + 2].float(), V[i:i + 2].float()
            s = (q @ k.transpose(-1, -2)) * scale
            outs.append((s.softmax(-1) @ v).half())
            del q, k, v, s
        eager = torch.cat(outs)
        out["d_naive"] = float((o_naive.float() - eager.float()).abs().max())
        del eager, outs
    # 任一锚点可用就判对错；两个都 None（超大 N）→ None = 本规模未校验，不算通过也不算失败
    ds = [d for d in (out["d_naive"], out["d_flash"]) if d is not None]
    out["ok"] = bool(all(d <= 2e-2 for d in ds)) if ds else None

    del Q, K, V
    torch.cuda.empty_cache()
    return out


def shares(flops: float, nbytes: float, ms: float, tflops: float, bw: float) -> tuple[float, float]:
    """返回 (算力份额, 表观带宽份额)。表观带宽 >100% ⇒ 结构流量被 L2 吸收了。"""
    ff = (flops / (ms / 1e3) / 1e12) / tflops
    fb = (nbytes / (ms / 1e3) / 1e9) / bw
    return ff, fb


def verdict(ff: float, fb: float, resident: bool) -> str:
    """瓶颈判定，只用**实测份额**。
    屋脊点/AI 在这里不可用：AI 得用真实 HBM 流量，而结构流量（含 N² 物化 / K/V 重读）
    会被 L2 吃掉一块，表观带宽 >100% 就是它失真的直接信号。"""
    if resident:
        return "L2 驻留（N² 没真走 HBM，HBM roofline 不适用）"
    if ff >= 0.8:
        return "compute-bound（结构流量高估，重读走 L2）" if fb > 1.1 else "compute-bound"
    if fb > 1.1:
        return "过渡区（算力未打满 + 带宽>100% → 真实流量远低于结构值）"
    if fb >= 0.8:
        return "memory-bound"
    return "latency/占用不足"


def report(rows: list[dict], tflops: float, bw: float, D: int, BM: int, l2_mb: float) -> int:
    rc = 0
    ridge = tflops * 1e12 / (bw * 1e9)  # FLOP/byte：roofline 两条线的交点
    print("\n=== roofline 标定（先量两条边，再谈预测）===")
    print(f"fp16 GEMM 实测算力天花板 : {tflops:6.2f} TFLOPS")
    print(f"实测带宽天花板           : {bw:6.0f} GB/s")
    print(f"屋脊点                   : {ridge:6.1f} FLOP/byte  ← AI 低于它 = memory-bound")

    print("\n=== 模型预测（跑前写下，不许看完再编）===")
    print(f"naive  AI 极限 = 2D/5 = {2 * D / 5:.1f} FLOP/byte，**与 N 无关** → 全程 memory-bound")
    print(f"flash  AI 含 K/V 重读 → 趋近 D = {D}.0；若重读命中 L2 → 随 N 线性增长（上限 N/2）")
    print(f"屋脊点 {ridge:.1f} 与 D={D} 同量级 → 预期 flash 在最大 N 处**刚跨过**临界点")

    print("\n=== 逐规模实测 ===")
    has_sdpa = any(x.get("t_sdpa") for x in rows)
    print(f"{'N':>6} {'naive':>8} {'flash':>8} {'倍数':>7} {'f-TFLOPS':>9} {'f-GB/s':>7} "
          f"{'预测':>8} {'实/预':>6} {'峰值MB n/f':>14} {'误差n/f':>12} {'判定':>12}"
          + (f" {'SDPA':>8} {'官方/我':>8}" if has_sdpa else ""))
    for r in rows:
        m, N = r["m"], r["N"]
        if not r["t_flash"]:
            note = r.get("resource") or "显存不够，缩 --heads/--sizes/--block"
            print(f"{N:>6} {'—':>8} {'—':>8}  跑不了：{note}")
            rc = 1
            continue
        t_naive = r["t_naive"]
        speedup = f"{t_naive / r['t_flash']:.2f}x" if t_naive else "  n/a"
        tf = m["flops"] / (r["t_flash"] / 1e3) / 1e12
        gb = m["flash_bytes"] / (r["t_flash"] / 1e3) / 1e9
        pred_naive = max(m["flops"] / (tflops * 1e12), m["naive_bytes"] / (bw * 1e9)) * 1e3
        ratio = f"{t_naive / pred_naive:.2f}" if t_naive else "  n/a"
        pn, pf = r["peak_naive"], r["peak_flash"]
        mem = (f"{pn:6.0f}/{pf if pf is not None else 0:.1f}"
               if pn is not None else f"{'OOM':>6}/{pf if pf is not None else 0:.1f}")
        err = " / ".join("—" if r[k] is None else f"{r[k]:.1e}"
                         for k in ("d_naive", "d_flash"))
        if r["ok"] is False:
            flag = "WRONG"
            rc = 1
        elif r["ok"] is None:
            flag = "未校验"
        else:
            flag = "ok"
        if r["oom"]:
            flag += "/OOM预期"
        ts = r.get("t_sdpa")
        suffix = ""
        if has_sdpa:
            suffix = (f" {ts:8.3f} {ts / r['t_flash']:8.2f}" if ts else f" {'—':>8} {'—':>8}")
        print(f"{N:>6} {t_naive if t_naive else float('nan'):8.3f} {r['t_flash']:8.3f} "
              f"{speedup:>7} {tf:9.2f} {gb:7.0f} {pred_naive:8.3f} {ratio:>6} "
              f"{mem:>14} {err:>12} {flag:>12}" + suffix)
        if r["oom"]:
            print(f"        └ naive 在此规模**跑不动**：S+P 模型预测 "
                  f"{m['naive_peak_bytes']/1024**3:.2f} GB，flash 只要 "
                  f"{m['flash_peak_bytes']/1024**3:.3f} GB（实测峰值差 "
                  f"{(pn if pn else 0)/max(pf, 1e-9):.0f}×）")

    print("\n=== 偏差定位（屋脊点判不了，就用实测份额反查）===")
    print(f"L2 = {l2_mb:.0f} MB；带宽天花板用 1读1写 copy 标定，读写混合流本就能跑出更高表观值")
    for r in rows:
        m, N = r["m"], r["N"]
        if not r["t_flash"]:
            continue
        pn = r["peak_naive"]
        res_n = (pn is not None and pn <= 1.5 * l2_mb)   # 34MB vs L2 32MB 属边界，按驻留算
        ff_n, fb_n = shares(m["flops"], m["naive_bytes"], r["t_naive"], tflops, bw) \
            if r["t_naive"] else (float("nan"), float("nan"))
        ff_f, fb_f = shares(m["flops"], m["flash_bytes"], r["t_flash"], tflops, bw)
        line = (f"N={N:<5} naive 算力 {ff_n*100:5.0f}% / 表观带宽 {fb_n*100:5.0f}% → "
                f"{verdict(ff_n, fb_n, res_n) if r['t_naive'] else '未跑（OOM）':<26}"
                f" | flash 算力 {ff_f*100:5.0f}% / 表观带宽 {fb_f*100:5.0f}% → "
                f"{verdict(ff_f, fb_f, False)}")
        print(line)
        if fb_f > 1.1:
            print(f"        └ flash 表观带宽 {fb_f*100:.0f}% >100% → 结构流量高估，"
                  f"K/V 重读约 {(1 - 1/fb_f)*100:.0f}% 被 L2 吸收（口径粗，量级可信）；"
                  f"所以**不能**用结构流量 AI 对屋脊点判 regime")
        if r["t_naive"] and res_n:
            print(f"        └ naive 的 S+P 峰值 {pn:.0f} MB ≤ L2 {l2_mb:.0f} MB → N² 流量没真走 HBM，"
                  f"naive 白捡加速，倍数被压低（不是 flash 不行）")

    print("\n=== 结论 ===")
    big = [r for r in rows if r["t_flash"]]
    if big:
        r = big[-1]
        m = r["m"]
        ff, fb = shares(m["flops"], m["flash_bytes"], r["t_flash"], tflops, bw)
        print(f"最大规模 N={r['N']}：flash 结构 AI = {m['ai_flash']:.1f} FLOP/byte < 屋脊点 "
              f"{ridge:.1f} → 按结构流量该是 memory-bound，**实测却打满算力 "
              f"{ff*100:.0f}%（带宽表观 {fb*100:.0f}%）**")
        print(f"  → 判定（实测口径）：{verdict(ff, fb, False)}。"
              f"结构 AI 在此**只能定性、不能定 regime**，因为重读走 L2")
        # naive 与 flash 的倍数趋势是否单调上升（模型的核心预测）
        sp = [(x["N"], x["t_naive"] / x["t_flash"]) for x in rows if x["t_naive"]]
        print("  倍数随 N：" + " → ".join(f"N{n} {s:.2f}×" for n, s in sp))
        res_by_n = {x["N"]: (x["peak_naive"] or 0) <= 1.5 * l2_mb for x in rows}
        tail = [s for n, s in sp if not res_by_n[n]]
        if len(tail) >= 2 and all(b >= a - 0.15 for a, b in zip(tail, tail[1:])):
            print(f"  出 L2 的区段单调不降（{tail[0]:.2f}× → {tail[-1]:.2f}×）→ 趋势预测成立；"
                  f"L2 内那 {len(sp) - len(tail)} 个点倍数失真（被 naive 的意外加速污染）")
        else:
            print("  出 L2 的区段倍数非单调 → 预测**未成立**，得回查流量模型")
            rc = 1
        # 稳态倍数有闭式：naive 贴带宽线、flash 贴算力线 ⇒ 比值 = ridge / AI_naive
        plateau = ridge / m["ai_naive"]
        if not tail:
            print("  本组规模 naive 全在 L2 内，稳态倍数无法测——把 --sizes 拉大")
        else:
            print(f"  ⚠ 但**不是一直涨**：naive 顶在带宽线、flash 顶在算力线，比值必然饱和。")
            print(f"     闭式预测 稳态倍数 = 屋脊点/naive算强度 = {ridge:.1f}/{m['ai_naive']:.1f} = "
                  f"{plateau:.2f}× ；末点实测 {tail[-1]:.2f}× → 偏差 {(tail[-1]/plateau-1)*100:+.0f}%")
            print(f"     ⇒ 换机器/换 D 都能先算出上限，不必跑：D 越大 AI_naive=2D/5 越高 → 倍数越小")
    sd = [x for x in rows if x.get("t_sdpa")]
    if sd:
        r = sd[-1]
        print(f"  工业基线 N={r['N']}：我这版 flash {r['t_flash']:.3f} ms vs PyTorch SDPA "
              f"{r['t_sdpa']:.3f} ms → 官方/我 = {r['t_sdpa'] / r['t_flash']:.2f}"
              + ("（我这版更快）" if r['t_sdpa'] > r['t_flash']
                 else "（官方更快：我没调 num_stages / 无 causal / 无 warp 特化，属教学版）"))
    print("\n一句话：naive 的算强度与 N 无关（被 N² 物化钉死在 2D/5），flash 顶在算力线上；")
    print("所以倍数随 N **趋于常数 ridge/(2D/5)**，而非无限增大——长序列上真正的分水岭是显存：")
    print("naive 先 OOM 跑不了，不是跑得慢。")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--heads", type=int, default=32, help="T = B*H 的总头数")
    ap.add_argument("--dim", type=int, default=64, help="head_dim（须为 2 的幂）")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--copy-mb", type=float, default=128.0)
    ap.add_argument("--gemm", type=int, default=4096)
    ap.add_argument("--sdpa-bench", action="store_true",
                    help="额外给 PyTorch 官方 SDPA 计时作工业基线（默认只拿来对拍正确性）")
    args = ap.parse_args()

    if not _require_cuda():
        return 0

    import torch

    p = torch.cuda.get_device_properties(0)
    smem = getattr(p, "shared_memory_per_multiprocessor", 0) / 1024
    print(f"GPU : {p.name} · {p.multi_processor_count} SM · L2 {p.L2_cache_size/1024/1024:.0f} MB · "
          f"每 SM 共享内存 {smem:.0f} KB · VRAM {p.total_memory/1024**3:.1f} GB")
    print(f"配置: T(heads)={args.heads} · head_dim={args.dim} · BLOCK={args.block} · warps={args.warps}")
    print(f"模型: FLOPs = 4·T·N²·D（两种写法**完全相同**）；差异只在 S/P 是否物化\n")

    tflops, bw = calibrate(args.copy_mb, args.gemm)
    naive_run = build_naive()
    flash_run = build_flash()

    rows = []
    for N in args.sizes:
        print(f"--- N={N} ---")
        rows.append(row_for(N, args.heads, args.dim, args.block, args.warps,
                            naive_run, flash_run, tflops, bw, args.sdpa_bench))
    return report(rows, tflops, bw, args.dim, args.block, p.L2_cache_size / 1024 / 1024)


if __name__ == "__main__":
    sys.exit(main())
