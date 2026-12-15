#!/usr/bin/env python3
"""05 · 上游对照：triton-lang/triton#4541（fused-attention tutorial 的反向忽略 causal）

这不是 roofline lab，是一次**上游缺陷复现 + 归档**，和 01–04 不是一类东西：

  * 3.6.0 的 `_attn_bwd` 根本没有 `CAUSAL` 参数，`backward()` 里 `ctx.causal` 存而不用
    → `causal=False` 时前向正常、**反向 dq/dk/dv 全错**（误差约为梯度量级的 93–103%）
  * tutorial 自己的测试就写着 `parametrize("causal", [True])  # FIXME: Non-causal tests do not pass`
  * PR #8565（`dad2ba096`，merged 2025-11-24）修掉，**首个含修复的 release = 3.7.0**

方法要点（这条是本脚本存在的理由）：同时比**两个互相独立的参考**——fp32 精确 eager，
和 tutorial 自带的那份 fp16 eager。若两者都与 triton 对不上、而彼此又一致，就排除了
"精度问题"这一解释，剩下的只能是 kernel 错。只看一个参考是分不出来的。

用法（tutorial 文件不入库，用 curl 现取 + sha256 记版本，见 results.md §05）：

    curl -sO https://raw.githubusercontent.com/triton-lang/triton/v3.6.0/python/tutorials/06-fused-attention.py
    python3 05_upstream_4541.py --tutorial ./06-fused-attention.py

多版本对照时**不要**动已装的主版本：

    pip install --target /tmp/t370 triton==3.7.0
    PYTHONPATH=/tmp/t370 python3 05_upstream_4541.py --tutorial ./06-fused-attention.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys

import torch

# 修复 #8565 首次进入的 release；低于它应当复现出 FAIL
FIXED_SINCE = (3, 7)


def parse_args():
    p = argparse.ArgumentParser(
        description="复现 triton#4541：fused-attention tutorial 的反向忽略 causal（只读上游文件，不改它）")
    p.add_argument("--tutorial", default="06-fused-attention.py",
                   help="上游 tutorial 文件路径（从对应 release 的 tag 现取）")
    p.add_argument("--z", type=int, default=1, help="batch，默认 1")
    p.add_argument("--h", type=int, default=2, help="heads，默认 2")
    p.add_argument("--n", type=int, default=1024, help="N_CTX，默认 1024")
    p.add_argument("--d", type=int, default=64, help="HEAD_DIM，默认 64")
    p.add_argument("--sm-scale", type=float, default=0.5, help="sm_scale，默认 0.5")
    p.add_argument("--seed", type=int, default=20, help="随机种子，默认 20（与 tutorial 的 test_op 一致）")
    p.add_argument("--tol", type=float, default=1e-2, help="判定门，默认 1e-2（tutorial 用 atol=1e-2, rtol=0）")
    p.add_argument("--causal", choices=["both", "true", "false"], default="both",
                   help="测哪种 causal，默认两种都测")
    return p.parse_args()


def load_tutorial(path: str):
    """把上游 tutorial 当模块加载。文件必须存在，否则给出取文件的命令再退出。"""
    import os
    if not os.path.exists(path):
        sys.exit(f"找不到 tutorial 文件 {path}\n"
                 f"先按目标版本取一份，例如：\n"
                 f"  curl -sO https://raw.githubusercontent.com/triton-lang/triton/v3.6.0/"
                 f"python/tutorials/06-fused-attention.py")
    spec = importlib.util.spec_from_file_location("tut06", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def version_tuple(s: str):
    parts = []
    for x in s.split("+")[0].split(".")[:2]:
        parts.append(int(x) if x.isdigit() else 0)
    while len(parts) < 2:
        parts.append(0)
    return tuple(parts)


def eager_ref(q, k, v, dout, causal, tril, sm_scale, as_fp32):
    """两个参考：as_fp32=True 是精确参考；False 复刻 tutorial 自己那份 fp16 参考。"""
    dt = torch.float32 if as_fp32 else torch.float16
    a, b, c = q.detach().to(dt), k.detach().to(dt), v.detach().to(dt)
    a, b, c = a.requires_grad_(), b.requires_grad_(), c.requires_grad_()
    p = torch.matmul(a, b.transpose(2, 3)) * sm_scale
    if causal:
        p[:, :, tril == 0] = float("-inf")
    p = torch.softmax(p.float(), dim=-1)
    if not as_fp32:
        p = p.to(torch.float16)          # tutorial 就是 softmax 用 fp32、再 cast 回 fp16
    torch.matmul(p, c).backward(dout.float() if as_fp32 else dout)
    return a.grad, b.grad, c.grad


def main():
    a = parse_args()
    if not torch.cuda.is_available():
        print("无 CUDA 设备：本脚本要真机跑上游 kernel，这里打印提示并返回 0（不是脚本坏了）。\n"
              "有卡时先取一份上游 tutorial（不入库，用 sha256 记版本）：\n"
              "  curl -sO https://raw.githubusercontent.com/triton-lang/triton/v3.6.0/"
              "python/tutorials/06-fused-attention.py\n"
              "  python3 05_upstream_4541.py --tutorial ./06-fused-attention.py")
        return 0
    import triton
    tv = version_tuple(triton.__version__)
    expect_pass = tv >= FIXED_SINCE

    print(f"triton {triton.__version__}  torch {torch.__version__}")
    cap = torch.cuda.get_device_capability(0)
    print(f"device {torch.cuda.get_device_name(0)}  sm_{cap[0]}{cap[1]}")
    print(f"tutorial {a.tutorial}")
    print(f"形状 Z={a.z} H={a.h} N_CTX={a.n} HEAD_DIM={a.d}  sm_scale={a.sm_scale}  seed={a.seed}  门={a.tol:g}")
    print(f"#8565 修复自 {FIXED_SINCE[0]}.{FIXED_SINCE[1]} 起 → 本版本**期望 "
          f"{'PASS' if expect_pass else 'FAIL(causal=False)'}**")
    print("列义：“参考互证差”= |两个参考各自与 triton 的差| 的相对差。**FAIL 行应接近 0**"
          "（两个独立参考彼此一致 → 错在 kernel 而非精度）；PASS 行该列无意义（两边都是噪声级）。\n")

    tut = load_tutorial(a.tutorial)
    tril = torch.tril(torch.ones((a.n, a.n), device="cuda"))
    cases = [False, True] if a.causal == "both" else [a.causal == "true"]

    bad = 0
    for causal in cases:
        torch.manual_seed(a.seed)
        shape = (a.z, a.h, a.n, a.d)
        q = torch.empty(shape, dtype=torch.float16, device="cuda").normal_(0, .5).requires_grad_()
        k = torch.empty(shape, dtype=torch.float16, device="cuda").normal_(0, .5).requires_grad_()
        v = torch.empty(shape, dtype=torch.float16, device="cuda").normal_(0, .5).requires_grad_()
        dout = torch.randn_like(q)                       # 与 tutorial 同一个 RNG 位置

        r32 = eager_ref(q, k, v, dout, causal, tril, a.sm_scale, True)
        r16 = eager_ref(q, k, v, dout, causal, tril, a.sm_scale, False)

        qt, kt, vt = (q.detach().clone().requires_grad_(),
                      k.detach().clone().requires_grad_(),
                      v.detach().clone().requires_grad_())
        out = tut.attention(qt, kt, vt, causal, a.sm_scale, False).half()
        out.backward(dout)

        print(f"=== causal={causal} ===")
        # 前向也报一下：本缺陷只伤反向，前向两种情况都该远小于门
        pf = torch.matmul(q.detach().float(), k.detach().float().transpose(2, 3)) * a.sm_scale
        if causal:
            pf = pf.masked_fill(tril == 0, float("-inf"))
        d_out32 = (out.float() - torch.matmul(torch.softmax(pf, dim=-1), v.detach().float())).abs().max().item()
        print(f"  fwd out : vs_fp32={d_out32:.3e}  (本缺陷不伤前向，应远小于门)")
        for name, t, x, y in (("dq", qt.grad, r32[0], r16[0]),
                              ("dk", kt.grad, r32[1], r16[1]),
                              ("dv", vt.grad, r32[2], r16[2])):
            d32 = (t.float() - x).abs().max().item()
            d16 = (t.float() - y.float()).abs().max().item()
            mag = x.abs().max().item() or 1.0
            gate = "PASS" if d16 <= a.tol else "FAIL"
            # 两个参考互证：若 |tri-fp32| ≈ |tri-fp16ref|，说明参考之间一致，错在 triton
            agree = abs(d32 - d16) / max(d32, d16, 1e-12)
            print(f"  {name}    : vs_fp32={d32:.3e}  vs_tutorial_fp16={d16:.3e}  "
                  f"|ref|max={mag:.3e}  误差占量级={d32 / mag * 100:.0f}%  "
                  f"参考互证差={agree * 100:.1f}%  门={gate}")
            want = "PASS" if expect_pass else ("FAIL" if not causal else "PASS")
            if gate != want:
                bad += 1
                print(f"        ⚠ 与按版本的期望({want})不一致")
        print()

    print(f"自检：{'全部与期望一致' if bad == 0 else f'{bad} 项与期望不一致'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())