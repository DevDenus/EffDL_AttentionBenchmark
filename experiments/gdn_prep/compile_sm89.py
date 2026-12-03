"""Compile GDN preparation kernels for SM89 on Linux, without attaching a GPU.

python -m experiments.gdn_prep.compile_sm89 --output /tmp/gdn-build
Pass --fla-wheel /path/to/fla_core-0.6.0-py3-none-any.whl to compile reference
kernels from the release wheel at a declared configuration, without running its autotuner.
"""

import argparse
import ast
from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from zipfile import ZipFile

import triton
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from .kernel import fused_qk_beta_kernel


def load_reference(wheel, member, name, scratch):
    """Keep the upstream JIT body and decorator, bypassing GPU autodetection/autotuning."""
    source = wheel.read(member).decode()
    fn = next(node for node in ast.parse(source).body
              if isinstance(node, ast.FunctionDef) and node.name == name)
    jit = fn.decorator_list[-1]
    fragment = "\n".join(source.splitlines()[jit.lineno - 1:fn.end_lineno])
    if not fragment.startswith("@triton.jit"):
        raise ValueError(f"{name} has no Triton JIT decorator")
    path = scratch / f"{name}.py"
    path.write_text("import triton\nimport triton.language as tl\n\n" + fragment + "\n")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return getattr(module, name)


def compile_one(fn, types, constants, warps, destination):
    signature = dict(zip(fn.arg_names, types, strict=True))
    for key in constants:
        if signature[key] != "constexpr":
            raise ValueError(f"Signature for {key} must be constexpr")
    src = ASTSource(fn, signature, constexprs=constants)
    target = GPUTarget("cuda", 89, 32)
    log = io.StringIO()
    with redirect_stdout(log):
        built = triton.compile(src, target=target, options={"num_warps": warps})
    ptx, cubin = built.asm["ptx"], built.asm["cubin"]
    if ".target sm_89" not in ptx or not cubin.startswith(b"\x7fELF"):
        raise RuntimeError(f"No SM89 PTX / ELF binary generated for {fn.__name__}")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "kernel.ptx").write_text(ptx)
    (destination / "kernel.cubin").write_bytes(cubin)
    assembler_log = log.getvalue()
    (destination / "ptxas.log").write_text(assembler_log)

    def assembler_stat(pattern):
        match = re.search(pattern, assembler_log)
        return int(match.group(1)) if match else None

    return {
        "kernel": fn.__name__, "target": "sm_89", "triton": triton.__version__,
        "constants": constants, "signature": signature, "num_warps": warps,
        "shared_bytes": built.metadata.shared,
        "registers_per_thread": assembler_stat(r"Used (\d+) registers"),
        "spill_store_bytes": assembler_stat(r"(\d+) bytes spill stores"),
        "spill_load_bytes": assembler_stat(r"(\d+) bytes spill loads"),
        "cubin_bytes": len(cubin), "cubin_sha256": sha256(cubin).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dims", nargs="+", type=int, default=[32, 64])
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--fla-wheel", type=Path)
    args = parser.parse_args()
    if triton.__version__ != "3.8.0":
        parser.error("this experiment is pinned to Triton 3.8.0")
    if any(not 1 <= dim <= 512 for dim in args.dims):
        parser.error("--dims must be in [1,512] for the tiled FLA reference")
    knobs.nvidia.dump_ptxas_log = True
    knobs.compilation.always_compile = True
    ptr = "*" + args.dtype
    experiments = {}
    with tempfile.TemporaryDirectory() as directory:
        if args.fla_wheel:
            with ZipFile(args.fla_wheel) as wheel:
                if "fla_core-0.6.0.dist-info/METADATA" not in wheel.namelist():
                    parser.error("--fla-wheel must contain fla-core 0.6.0")
                norm = load_reference(wheel, "fla/modules/norm/l2norm.py", "l2norm_fwd_kernel", Path(directory))
                gate = load_reference(wheel, "fla/ops/common/gate.py", "fused_beta_sigmoid_fwd_kernel", Path(directory))
            experiments["stock_gate"] = compile_one(
                gate, [ptr, "*fp32", "fp32", "i32", "constexpr"], {"BLOCK_SIZE": 2048},
                8, args.output / "stock_gate")
        for dim in args.dims:
            block_dim = triton.next_power_of_2(dim)
            rows = min(16, max(1, 8192 // block_dim))
            name = f"fused_d{dim}"
            experiments[name] = compile_one(
                fused_qk_beta_kernel, [ptr] * 5 + ["*fp32"] * 3 + ["i32"] + ["constexpr"] * 4,
                {"D": dim, "BLOCK_D": block_dim, "BLOCK_ROWS": rows, "BETA_SCALE": 1.0},
                4, args.output / name)
            if args.fla_wheel:
                name = f"stock_norm_d{dim}"
                experiments[name] = compile_one(
                    norm, [ptr, ptr, "*fp32", "fp32", "i32"] + ["constexpr"] * 4,
                    {"D": dim, "BD": block_dim, "NB": 1, "BT": rows}, 4, args.output / name)
    report = {"builds": experiments, "reference_wheel_sha256":
              sha256(args.fla_wheel.read_bytes()).hexdigest() if args.fla_wheel else None}
    encoded = json.dumps(report, indent=2)
    (args.output / "resources.json").write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
