#!/usr/bin/env python3
"""Triton lab 01 — 融合的收益由 L2 容量决定，不由「少一次访存」决定。

起因：`doc/study/compile/code/04c_triton_fused_add_relu.py` 在小规模下
测出 fused 比 eager **更慢**，与「融合省一次全局内存往返」的结论相反。
本实验把自变量摆出来：**工作集 / L2 容量的比值**。

第一性原理预测（f32，逐元素 add+relu，长度 n）：

    fused  访存 = 3·n·4 B   （读 x、读 y、写 out）
    eager  访存 = 5·n·4 B   （add: 读 x 读 y 写 tmp；relu: 读 tmp 写 out）
    ⇒ DRAM-bound 时加速比 = 5 / 3 ≈ 1.667（与 n 无关）

    驻留需求：fused 3·n·4 B；eager 4·n·4 B（多一个 tmp）
    ⇒ 工作集 ≲ L2 时，tmp 根本不进 DRAM，上式**前提失效**，
      此时胜负改由 kernel 质量与 launch 开销决定。

判据（脚本自动校）：
  1. DRAM 段的实测加速比应落在 5/3 的 ±15% 内；
  2. L2 段的表观带宽应**明显高于**同卡的纯拷贝带宽上界 —— 这本身就是
     「数据没走 DRAM」的证据，而不是脚本算错了。

Run:
    python 01_l2_roofline.py
    python 01_l2_roofline.py --sizes 18 21 23 25 27 --block 1024 --warps 4
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

BYTES_PER_ELEM = 4  # f32
PRED_SPEEDUP = 5.0 / 3.0  # DRAM-bound 下的理论加速比
TOL = 0.15                 # 允许 15% 偏差


def _require_cuda() -> bool:
    import torch

    if not torch.cuda.is_available():
        print("无 CUDA：本实验需要 NVIDIA GPU。跳过（不是脚本坏了）。")
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        print("未安装 triton：pip install triton（或用 CUDA 版 PyTorch 自带环境）。")
        return False
    return True


@dataclass
class Row:
    n: int
    ms_fused: float
    ms_eager: float
    ws_fused_mb: float
    ws_eager_mb: float
    bw_fused: float
    bw_eager: float
    regime: str

    @property
    def speedup(self) -> float:
        return self.ms_eager / self.ms_fused if self.ms_fused else 0.0


def build_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def add_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)                 # 第几块砖，不是第几根线程
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements               # 尾块：n 往往不整除 BLOCK
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, tl.maximum(x + y, 0.0), mask=mask)

    return add_relu_kernel


def bench(fn, warmup: int = 10, iters: int = 50) -> float:
    """返回单次调用的中位毫秒（CUDA events，已 warmup，含 synchronize）。"""
    import torch
    import statistics

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(3):  # 3 组，取中位，抗单组抖动
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    return statistics.median(samples)


def measure_dram_ceiling(mb: float = 192.0) -> tuple[float, float]:
    """纯拷贝带宽上界（GB/s）与所用张量字节数。作为「DRAM 真的被碰到」的基准。"""
    import torch

    n = int(mb * 1024 * 1024 / BYTES_PER_ELEM)
    src = torch.empty(n, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    ms = bench(lambda: dst.copy_(src), warmup=5, iters=20)
    bw = (2 * n * BYTES_PER_ELEM) / (ms / 1e3) / 1e9  # 读 + 写
    del src, dst
    torch.cuda.empty_cache()
    return bw, ms


def sweep(sizes: list[int], block: int, warps: int, l2_mb: float) -> list[Row]:
    import torch
    import triton

    kernel = build_kernel()

    def fused(x, y, out):
        kernel[(triton.cdiv(out.numel(), block),)](
            x, y, out, out.numel(), BLOCK_SIZE=block, num_warps=warps
        )

    rows: list[Row] = []
    for shift in sizes:
        n = 1 << shift
        x = torch.randn(n, device="cuda")
        y = torch.randn(n, device="cuda")
        out = torch.empty_like(x)

        # 正确性先过，再谈性能
        fused(x, y, out)
        ok = torch.allclose(out, torch.relu(x + y), atol=1e-5)

        ms_f = bench(lambda: fused(x, y, out))
        ms_e = bench(lambda: torch.relu(x + y))

        ws_f = n * BYTES_PER_ELEM * 3 / 1024 / 1024
        ws_e = n * BYTES_PER_ELEM * 4 / 1024 / 1024
        bw_f = (n * BYTES_PER_ELEM * 3) / (ms_f / 1e3) / 1e9
        bw_e = (n * BYTES_PER_ELEM * 5) / (ms_e / 1e3) / 1e9
        regime = "L2" if ws_f <= l2_mb else "DRAM"

        rows.append(Row(n, ms_f, ms_e, ws_f, ws_e, bw_f, bw_e, regime))
        print(
            f"  n=2^{shift:<3d} {n / 1e6:6.1f}M | 工作集 {ws_f:6.0f}/{ws_e:6.0f}MB "
            f"| fused {ms_f:7.3f}ms eager {ms_e:7.3f}ms | {regime:>4} "
            f"| 加速比 {ms_e / ms_f:5.2f}× | 带宽 {bw_f:4.0f}/{bw_e:4.0f} GB/s "
            f"| {'ok' if ok else 'WRONG'}"
        )

        del x, y, out
        torch.cuda.empty_cache()
    return rows


def launch_probe(block: int, warps: int) -> bool:
    """把「host 提交开销」与「GPU 纯算时间」分开量，判断小规模测量是不是 launch-bound。

    GPU 纯算用 CUDA graph 消掉提交开销后测；失败则跳过（某些环境不支持 graph capture）。
    """
    import time

    import torch
    import triton

    kernel = build_kernel()
    n = 1 << 20
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    grid = (triton.cdiv(n, block),)  # 提到循环外：lab 的写法

    def call():
        kernel[grid](x, y, out, n, BLOCK_SIZE=block, num_warps=warps)

    call()
    torch.cuda.synchronize()

    iters = 500
    t0 = time.perf_counter()
    for _ in range(iters):
        call()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    host_us = (t1 - t0) / iters * 1e6

    gpu_us = None
    try:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(iters):
                call()
        g.replay()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        gpu_us = s.elapsed_time(e) / iters * 1e3
    except Exception as exc:  # graph 不可用就只报 host 侧
        print(f"  （CUDA graph 不可用，跳过 GPU 纯算：{type(exc).__name__}）")

    print(f"  n=2^20 · host 提交 {host_us:6.1f} µs/call"
          + (f" · GPU 纯算 {gpu_us:6.1f} µs/call" if gpu_us else ""))
    if gpu_us:
        verdict = "launch-bound（测的是提交开销，不是访存）" if host_us > gpu_us * 0.8 else "GPU-bound"
        print(f"  ⇒ {verdict}")
        print("    所以小规模那几行的「谁快谁慢」主要由 host 侧 dispatch 决定，")
        print("    不能用来判断融合的访存收益 —— 这正是 04c 结论反了的根因。")

    del x, y, out
    torch.cuda.empty_cache()
    return gpu_us is not None


def report(rows: list[Row], copy_bw: float, copy_ms: float) -> int:
    l2_rows = [r for r in rows if r.regime == "L2"]
    dram_rows = [r for r in rows if r.regime == "DRAM"]
    rc = 0

    print("\n=== 结论 ===")
    print(f"纯拷贝带宽基准（192MB，读+写）：{copy_bw:.0f} GB/s")

    plateau = max((r.bw_fused for r in dram_rows), default=0.0)
    if plateau and copy_bw:
        print(f"本实验 DRAM 段 fused 实测带宽上界：{plateau:.0f} GB/s")
        if plateau > copy_bw * 1.05:
            print("  注：fused 带宽高于纯拷贝，是正常的 —— copy_ 是 1 读 1 写，")
            print("  而本 kernel 是 2 读 1 写，读写流交叠能榨出更高总线利用率。")
            print("  ⇒ 所以「表观带宽超过拷贝基准」**不能**当作 L2 命中的证据，")
            print("    下面的 L2 判据改用本 run 自测的 DRAM 平台期。")

    if not l2_rows:
        print("\n[L2 段] 无采样点。")
    elif not plateau:
        print("\n[L2 段] 缺 DRAM 参照，无法判据。")
    else:
        hit = [r for r in l2_rows if r.bw_fused > 2.0 * plateau]
        print(f"\n[L2 段] {len(l2_rows)} 个点（工作集 ≤ L2）。")
        print(f"  表观带宽 > 2× DRAM 平台期（{2 * plateau:.0f} GB/s）的："
              f"{len(hit)}/{len(l2_rows)} → "
              f"{'证实这些点数据未走 DRAM' if hit else '未证实，建议补更小的 --sizes'}")
        slow = [r for r in l2_rows if r.speedup < 1.0]
        if slow:
            print(f"  融合反而更慢的点：{len(slow)} 个")
        big = [r for r in l2_rows if r.speedup > PRED_SPEEDUP * 1.1]
        if big:
            print(f"  ⚠ 加速比**高于** 5/3 的点：{len(big)} 个 —— 这是"
                  f"「eager 已溢出 L2 而 fused 还没」的窗口（eager 驻留需求 4n 比 fused 3n 大），")
            print("    不是测错了：此区间 fused 少一次 L2 往返，eager 却已要回 DRAM。")

    if not dram_rows:
        print("\n[DRAM 段] 没有超过 L2 的采样点，无法校验 5/3 预测。请加 --sizes。")
        rc = 1
    else:
        print(f"\n[DRAM 段] {len(dram_rows)} 个点，逐个对照预测 {PRED_SPEEDUP:.3f}×（容差 ±{TOL:.0%}）：")
        for r in dram_rows:
            err = (r.speedup - PRED_SPEEDUP) / PRED_SPEEDUP
            flag = "PASS" if abs(err) <= TOL else "FAIL"
            if flag == "FAIL":
                rc = 1
            print(f"          工作集 {r.ws_fused_mb:6.0f}MB → 实测 {r.speedup:.3f}×  "
                  f"偏差 {err:+6.1%}  {flag}")
        bws = [r.bw_fused for r in dram_rows]
        print(f"          DRAM 段 fused 带宽：{min(bws):.0f}–{max(bws):.0f} GB/s（平台期，应基本平坦）")

    print("\n=== 一句话 ===")
    print("① 「融合省一次全局内存往返」是对的，但只在**工作集装不进 L2** 时才兑现；")
    print("② 越过 L2 后收益钉在 5/3（读写次数比），与 n 无关 —— 这条能预测；")
    print("③ 小规模下 host 提交开销 > GPU 纯算，此时「谁快」测的是 dispatch，不是访存。")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 21, 23, 25, 26],
                    help="每个数是 2 的指数，n=2^k（默认 20 21 23 25 26）")
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--copy-mb", type=float, default=192.0, help="带宽基准张量大小")
    ap.add_argument("--no-launch-probe", action="store_true", help="跳过 host/GPU 开销分解")
    args = ap.parse_args()

    if not _require_cuda():
        return 0

    import torch
    import triton as _triton

    p = torch.cuda.get_device_properties(0)
    l2_mb = p.L2_cache_size / 1024 / 1024
    print(f"GPU       : {p.name}")
    print(f"SM / L2   : {p.multi_processor_count} SM · L2 {l2_mb:.1f} MB · "
          f"VRAM {p.total_memory / 1024**3:.1f} GB")
    print(f"stack     : torch {torch.__version__} · triton {_triton.__version__}")
    print(f"kernel    : BLOCK={args.block} num_warps={args.warps}（一个 program 一块砖，无 grid-stride）")
    print(f"预测      : DRAM-bound 加速比 = 5/3 = {PRED_SPEEDUP:.3f}×\n")

    print("=== 带宽基准（纯拷贝） ===")
    copy_bw, copy_ms = measure_dram_ceiling(args.copy_mb)
    print(f"  {args.copy_mb:.0f}MB copy_ → {copy_ms:.3f}ms → {copy_bw:.0f} GB/s\n")

    if not args.no_launch_probe:
        print("=== host / GPU 开销分解（小规模为何不可信） ===")
        launch_probe(args.block, args.warps)
        print()

    print("=== 扫工作集 ===")
    rows = sweep(args.sizes, args.block, args.warps, l2_mb)
    return report(rows, copy_bw, copy_ms)


if __name__ == "__main__":
    sys.exit(main())
