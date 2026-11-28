#!/usr/bin/env python3
"""GPU value tests for the `python` feature: every binding that takes a GpuDevice, checked against integer /
float arithmetic written out here (not computed by the crate). Runs only on a machine with a hardware GPU:
the extension module path is argv[1]; it prints the adapter info and one line per check, and exits 1 on any
failure or when no check ran."""

import importlib.util
import random
import sys

spec = importlib.util.spec_from_file_location("alice_trt", sys.argv[1])
trt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trt)

rng = random.Random(20261128)
passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"ok   {name}")
    else:
        failed += 1
        print(f"FAIL {name} {detail}")


def ternary(n):
    return [rng.choice((-1, 0, 1)) for _ in range(n)]


def matvec(w, x, out_f, in_f, scale=1.0):
    return [scale * sum(w[o * in_f + i] * x[i] for i in range(in_f)) for o in range(out_f)]


dev = trt.GpuDevice()
print("adapter:", dev.info)

# tensor upload / download
data = [rng.randint(-50, 50) / 4 for _ in range(257)]
t = trt.GpuTensor.from_f32(dev, data, [257])
check("tensor round trip", t.download(dev) == data and t.shape == [257] and t.len == 257)
z = trt.GpuTensor.zeros(dev, [3, 5])
check("zeros", z.download(dev) == [0.0] * 15 and z.shape == [3, 5])

comp = trt.TernaryCompute(dev)
for out_f, in_f in [(1, 1), (5, 37), (16, 64), (33, 129)]:
    w = ternary(out_f * in_f)
    x = [float(rng.randint(-8, 8)) for _ in range(in_f)]  # small integers: every sum is exact in f32
    gw = trt.GpuTernaryWeight.from_ternary(dev, w, out_f, in_f)
    check(f"weight dims {out_f}x{in_f}", (gw.out_features, gw.in_features) == (out_f, in_f))
    y = comp.matvec(dev, trt.GpuTensor.from_f32(dev, x, [in_f]), gw).download(dev)
    check(f"matvec {out_f}x{in_f}", y == matvec(w, x, out_f, in_f), f"{y[:4]} vs {matvec(w, x, out_f, in_f)[:4]}")
    gs = trt.GpuTernaryWeight.from_ternary_scaled(dev, w, out_f, in_f, 0.5)
    ys = comp.matvec(dev, trt.GpuTensor.from_f32(dev, x, [in_f]), gs).download(dev)
    check(f"scaled matvec {out_f}x{in_f}", ys == matvec(w, x, out_f, in_f, 0.5))

# batch: rows of the input are independent vectors
out_f, in_f, batch = 7, 40, 3
w = ternary(out_f * in_f)
xs = [[float(rng.randint(-8, 8)) for _ in range(in_f)] for _ in range(batch)]
gw = trt.GpuTernaryWeight.from_ternary(dev, w, out_f, in_f)
yb = comp.matmul_batch(dev, trt.GpuTensor.from_f32(dev, sum(xs, []), [batch, in_f]), gw, batch).download(dev)
check("matmul_batch", yb == sum((matvec(w, x, out_f, in_f) for x in xs), []))

# relu in place
r = trt.GpuTensor.from_f32(dev, [-2.0, -0.5, 0.0, 0.5, 3.0], [5])
comp.relu_inplace(dev, r)
check("relu_inplace", r.download(dev) == [0.0, 0.0, 0.0, 0.5, 3.0])

# two-layer engine: relu(W1 x) then W2
h, in_f, out_f = 12, 20, 4
w1, w2 = ternary(h * in_f), ternary(out_f * h)
x = [float(rng.randint(-4, 4)) for _ in range(in_f)]
eng = trt.InferenceEngine()
eng.add_ternary_layer(dev, w1, h, in_f, 1)
eng.add_ternary_layer(dev, w2, out_f, h, 0)
check("engine layers", eng.num_layers == 2)
want = matvec(w2, [max(0.0, v) for v in matvec(w1, x, h, in_f)], out_f, h)
got = eng.forward(dev, comp, trt.GpuTensor.from_f32(dev, x, [in_f])).download(dev)
check("engine forward", got == want, f"{got} vs {want}")

wt = trt.GpuTernaryWeight.from_ternary(dev, ternary(3 * 4), 3, 4)
eng2 = trt.InferenceEngine()
eng2.add_layer(wt, 0)
try:
    eng2.add_layer(wt, 0)
    check("consumed weight refused", False)
except RuntimeError:
    check("consumed weight refused", True)

print(f"gpu checks: {passed} passed, {failed} failed")
sys.exit(0 if passed > 0 and failed == 0 else 1)
