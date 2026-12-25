"""own57.py SCORE_DIR OUTDIR [SKIP,...]: turn the 57 op programs that Merlin's own grader ran into kernel cases for IREE.

SCORE_DIR holds results.json and one bundle per form, with the MLIR, the inputs and the reference outputs.
Each case calls the unchanged program on the bundle's inputs, behind a barrier so that IREE cannot fold them.
"""
import json, os, re, sys
import numpy as np
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W + "/../kern/src")
import gen_kernels as g

score, out = sys.argv[1:3]
skip = sys.argv[3].split(",") if len(sys.argv) > 3 else []
sys.argv = [sys.argv[0], out]
ET = {"int8": "i8", "int32": "i32", "float32": "f32"}


def dense(a):
    data = np.ascontiguousarray(a).tobytes().hex().upper()
    return f'dense<"0x{data}">' if a.size > 1 else f"dense<{a.reshape(-1)[0]}>"


def build():
    for row in sorted(json.load(open(score + "/results.json")), key=lambda r: (r["form"], r["dir"])):
        d = os.path.join(score, os.path.basename(row["dir"]), "bundle")
        prog, = json.load(open(d + "/bundle.json"))["programs"]
        f = os.path.join(d, prog["dir"])
        name = "own_" + re.sub(r"\W", "_", row["form"].removeprefix("aten."))
        if name in skip: continue
        while any(c["name"] == name for c in g.CASES): name += "x"
        text = open(f + "/model.mlir").read()
        if '"func.func"' in text:
            body = text[text.index('"func.func"'):text.rindex("})")]
            body = body.replace('sym_name = "forward"', f'sym_name = "{name}_body", sym_visibility = "private"')
            body = re.sub(r', arg_attrs = \[(?:\{[^}]*\}(?:, )?)*\]', "", body)
        else:
            body = text[text.index("func.func @forward"):text.rindex("}")].replace("@forward", f"private @{name}_body")
        body = re.sub(r"\s*(?:attributes |attrs = )?\{(?:prov|m2m)\.(?:[^{}\"]|\"[^\"]*\")*\}", "", body)
        # The importer lets copy_ yield an i8 for an i32 element, which upstream MLIR rejects.
        if row["form"] == "aten.copy.default":
            body = re.sub(r'"linalg.yield"\((%\d+)\) : \(i8\)',
                r'%w = "arith.extsi"(\1) : (i8) -> i32\n      "linalg.yield"(%w) : (i32)', body)
        ins = np.load(f + "/inputs.npz"); outs = np.load(f + "/outputs.npz")
        args = [ins[a["key"]] for a in prog["arguments"]]
        refs = [outs[k] for k in outs.files]
        kind = lambda a: f"tensor<{''.join(f'{n}x' for n in a.shape)}{ET[str(a.dtype)]}>"
        rets = ", ".join(map(kind, refs))
        lines = []
        for i, a in enumerate(args):
            ty = kind(a)
            lines += [f"    %c{i} = arith.constant {dense(a)} : {ty}", f"    %a{i} = util.optimization_barrier %c{i} : {ty}"]
        call = ", ".join(f"%a{i}" for i in range(len(args)))
        n = len(refs)
        res = "%r" + (f":{n}" if n > 1 else "")
        ret = ", ".join(f"%r#{i}" for i in range(n)) if n > 1 else "%r"
        mlir = f"\n  {body}\n  func.func @{name}(%unused: tensor<1xi8>) -> ({rets}) {{\n" + "\n".join(lines) + \
            f"\n    {res} = func.call @{name}_body({call}) : ({', '.join(map(kind, args))}) -> ({rets})\n    return {ret} : {rets}\n  }}"
        f32 = refs[0].dtype == np.float32
        g.case(name, "M", "op", [(1, [1], "i8")], [list(r.shape) for r in refs], "f32" if f32 else "i8->i32", 0, mlir,
               lambda refs=refs, f32=f32: [r if f32 else r.astype(np.int64) for r in refs])


g.build_cases = build
g.main()
