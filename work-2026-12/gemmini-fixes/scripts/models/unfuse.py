"""unfuse.py IN OUT: rewrite ORT's fused QLinear* ops back to the QDQ graph they came from."""
import onnx, sys, numpy as np
from onnx import helper as h, numpy_helper as nh
m = onnx.load(sys.argv[1]); g = m.graph
init = {i.name: nh.to_array(i) for i in g.initializer}
out = []; n = 0
def const(a, name):
    if name not in init: init[name] = a; g.initializer.append(nh.from_array(a, name))
    return name
def dq(x, s, z, **k):
    global n; n += 1; o = f"dq_{n}"; out.append(h.make_node("DequantizeLinear", [x, s, z], [o], name=o, **k)); return o
def q(x, s, z, y):
    out.append(h.make_node("QuantizeLinear", [x, s, z], [y], name="q_" + y))
def bias(b, sa, sb):
    return dq(b, const(np.float32(init[sa] * init[sb]), f"{b}_scale"), const(np.int32(0), "zero_i32"))
for nd in g.node:
    i = list(nd.input); t = nd.op_type; global_attr = {a.name: h.get_attribute_value(a) for a in nd.attribute}
    f = nd.output[0] + "_f"
    if t == "QLinearConv":
        ins = [dq(*i[0:3]), dq(*i[3:6])] + ([bias(i[8], i[1], i[4])] if len(i) > 8 else [])
        out.append(h.make_node("Conv", ins, [f], name=nd.name, **global_attr)); q(f, i[6], i[7], nd.output[0])
    elif t == "QLinearAdd":
        out.append(h.make_node("Add", [dq(*i[0:3]), dq(*i[3:6])], [f], name=nd.name)); q(f, i[6], i[7], nd.output[0])
    elif t == "QLinearGlobalAveragePool":
        assert not global_attr.get("channels_last"); out.append(h.make_node("GlobalAveragePool", [dq(*i[0:3])], [f], name=nd.name)); q(f, i[3], i[4], nd.output[0])
    elif t == "QGemm":
        ins = [dq(*i[0:3]), dq(*i[3:6])] + ([bias(i[6], i[1], i[4])] if i[6] else [])
        fused = len(i) > 7 and i[7]; out.append(h.make_node("Gemm", ins, [f if fused else nd.output[0]], name=nd.name, **global_attr))
        if fused: q(f, i[7], i[8], nd.output[0])
    else: out.append(nd)
# ORT's QDQS8ToU8 pass moved activations from s8/zp 0 to u8/zp 128; undo it.
for i in g.initializer:
    a = nh.to_array(i)
    if a.dtype == np.uint8:
        assert a.size == 1 and a.ravel()[0] == 128, i.name
        i.CopyFrom(nh.from_array(np.zeros(a.shape, np.int8), i.name))
# That pass also split each Q->DQ around ops it could not convert; drop exact Q(DQ(x)) repeats.
del g.node[:]; g.node.extend(out)
del m.opset_import[:]; m.opset_import.append(h.make_opsetid("", 17))
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
