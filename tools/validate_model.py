#!/usr/bin/env python3
"""Compare one ONNX model on the IxRT plugin EP against ORT CPU or direct IxRT.

Floating outputs are judged by cosine similarity and relative L2 error.
Integer and bool outputs are judged by match rate, not cosine. The IxRT
session disables CPU fallback and checks the ORT profile for CPU nodes.
"""

import argparse
import ctypes
import json
import time
import traceback
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

EP_NAME = "TensorRTPluginExecutionProvider"
DEFAULT_EP_LIB = "/usr/local/corex/lib64/libonnxruntime_ep_tensorrt.so"
IXRT_PLUGIN = "/usr/local/corex/lib64/libixrt_plugin.so"
ONNX_DTYPE = {
    1: np.float32,
    2: np.uint8,
    3: np.int8,
    4: np.uint16,
    5: np.int16,
    6: np.int32,
    7: np.int64,
    9: np.bool_,
    10: np.float16,
    11: np.float64,
}


def percentile(samples, pct):
    ordered = np.sort(np.asarray(samples, dtype=np.float64))
    if ordered.size == 0:
        return None
    index = int(round((pct / 100.0) * (ordered.size - 1)))
    return float(ordered[index])


def load_feeds(path):
    data = np.load(path)
    return {name: data[name] for name in data.files}


def graph_inputs(model):
    initializers = {item.name for item in model.graph.initializer}
    inputs = []
    for item in model.graph.input:
        if item.name in initializers or not item.type.HasField("tensor_type"):
            continue
        inputs.append(item)
    return inputs


def parse_input_shapes(text):
    shapes = {}
    if not text:
        return shapes
    for entry in text.split(","):
        if not entry:
            continue
        name, spec = entry.rsplit(":", 1)
        shapes[name] = tuple(int(dim) for dim in spec.split("x"))
    return shapes


def make_feeds(model_path, input_shapes, seed):
    model = onnx.load(str(model_path), load_external_data=False)
    random = np.random.RandomState(seed)
    feeds = {}
    for item in graph_inputs(model):
        dims = []
        for index, dim in enumerate(item.type.tensor_type.shape.dim):
            if item.name in input_shapes:
                dims.append(int(input_shapes[item.name][index]))
            elif dim.HasField("dim_value") and dim.dim_value > 0:
                dims.append(int(dim.dim_value))
            else:
                dims.append(1)
        dtype = ONNX_DTYPE.get(item.type.tensor_type.elem_type, np.float32)
        shape = tuple(dims)
        if dtype == np.bool_:
            value = random.randint(0, 2, size=shape).astype(np.bool_)
        elif np.issubdtype(dtype, np.integer):
            value = random.randint(0, 8, size=shape).astype(dtype)
        else:
            value = random.randn(*shape).astype(dtype)
        feeds[item.name] = value
    return feeds


def model_is_dynamic(model_path, feed_names):
    model = onnx.load(str(model_path), load_external_data=False)
    for item in graph_inputs(model):
        if item.name not in feed_names:
            continue
        for dim in item.type.tensor_type.shape.dim:
            if not dim.HasField("dim_value") or dim.dim_value <= 0:
                return True
    return False


def profile_string(feeds):
    return ",".join(
        name + ":" + "x".join(str(dim) for dim in value.shape)
        for name, value in feeds.items()
    )


def summarize_feeds(feeds):
    return {
        name: {"shape": list(value.shape), "dtype": str(value.dtype)}
        for name, value in feeds.items()
    }


def gpu_name(device_id):
    try:
        import subprocess

        completed = subprocess.run(
            ["ixsmi", "-L"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in completed.stdout.splitlines():
            if line.startswith(f"GPU  {device_id}:") or line.startswith(f"GPU {device_id}:"):
                return line.split(":", 1)[1].split("(")[0].strip()
    except Exception:
        return ""
    return ""


def cosine_and_l2(reference, actual):
    finite = np.isfinite(reference) & np.isfinite(actual)
    if not np.any(finite):
        return None, None
    ref = reference[finite]
    got = actual[finite]
    diff = got - ref
    ref_norm = float(np.linalg.norm(ref))
    got_norm = float(np.linalg.norm(got))
    denom = ref_norm * got_norm
    if ref_norm == 0.0 and got_norm == 0.0:
        cosine = 1.0
    elif denom == 0.0:
        cosine = 0.0
    else:
        cosine = float(np.dot(ref, got) / denom)
    rel_l2 = float(np.linalg.norm(diff) / max(ref_norm, 1e-12))
    return cosine, rel_l2


def compare_outputs(reference, actual, output_names, rtol, atol):
    reports = []
    for name, ref, got in zip(output_names, reference, actual):
        ref_arr = np.asarray(ref)
        got_arr = np.asarray(got)
        item = {
            "name": name,
            "dtype": str(got_arr.dtype),
            "shape": list(got_arr.shape),
            "reference_shape": list(ref_arr.shape),
        }
        if ref_arr.shape != got_arr.shape or ref_arr.dtype != got_arr.dtype:
            item["error"] = "shape or dtype differs"
            item["mismatch_count"] = int(max(ref_arr.size, got_arr.size))
            item["ok"] = False
            reports.append(item)
            continue
        if got_arr.dtype == np.bool_ or np.issubdtype(got_arr.dtype, np.integer):
            mismatch = int(np.count_nonzero(ref_arr != got_arr))
            item["mismatch_count"] = mismatch
            item["match_rate"] = 1.0 - mismatch / max(ref_arr.size, 1)
            item["nan"] = 0
            item["inf"] = 0
        else:
            ref64 = ref_arr.astype(np.float64, copy=False).ravel()
            got64 = got_arr.astype(np.float64, copy=False).ravel()
            nan = int(np.count_nonzero(np.isnan(got64)))
            inf = int(np.count_nonzero(np.isinf(got64)))
            finite = np.isfinite(ref64) & np.isfinite(got64)
            diff = np.abs(got64 - ref64)
            item["nan"] = nan
            item["inf"] = inf
            item["nonfinite"] = nan + inf
            if np.any(finite):
                finite_diff = diff[finite]
                finite_ref = np.abs(ref64[finite])
                item["max_abs"] = float(np.max(finite_diff))
                item["mean_abs"] = float(np.mean(finite_diff))
                item["max_rel"] = float(np.max(finite_diff / np.maximum(finite_ref, 1e-12)))
            else:
                item["max_abs"] = None
                item["mean_abs"] = None
                item["max_rel"] = None
            cosine, rel_l2 = cosine_and_l2(ref64, got64)
            item["cosine"] = cosine
            item["rel_l2"] = rel_l2
            limit = atol + rtol * np.abs(ref64)
            item["mismatch_count"] = int(np.count_nonzero((~np.isfinite(got64)) | (diff > limit)))
            item["mismatch_ratio"] = item["mismatch_count"] / max(got64.size, 1)
        reports.append(item)
    return reports


def float_passes(item, min_cosine, max_rel_l2, max_abs_gate):
    if item.get("nonfinite"):
        return False
    cosine = item.get("cosine")
    rel_l2 = item.get("rel_l2")
    if cosine is None or cosine < min_cosine:
        return False
    rel_ok = rel_l2 is not None and rel_l2 <= max_rel_l2
    if max_abs_gate is None:
        return rel_ok
    abs_ok = item.get("max_abs") is not None and item["max_abs"] <= max_abs_gate
    return rel_ok or abs_ok


def judge(reports, args):
    if args.reference == "ixrt":
        min_cosine = 0.99999
        max_rel_l2 = 1e-4
        max_abs_gate = 1e-4
    elif args.fp16:
        min_cosine = 0.999
        max_rel_l2 = 0.02
        max_abs_gate = None
    else:
        min_cosine = 0.9999
        max_rel_l2 = 1e-3
        max_abs_gate = None
    if args.min_cosine is not None:
        min_cosine = args.min_cosine
    if args.max_rel_l2 is not None:
        max_rel_l2 = args.max_rel_l2
        max_abs_gate = None
    ok = True
    for item in reports:
        if item.get("error"):
            item["ok"] = False
            ok = False
            continue
        if "match_rate" in item:
            item["ok"] = item["match_rate"] >= args.min_int_match_rate
        elif args.strict:
            item["ok"] = item["mismatch_count"] == 0 and item.get("nonfinite", 0) == 0
        else:
            item["ok"] = float_passes(item, min_cosine, max_rel_l2, max_abs_gate)
        ok = ok and item["ok"]
    return ok, {
        "min_cosine": None if args.strict else min_cosine,
        "max_rel_l2": None if args.strict else max_rel_l2,
        "max_abs_gate": None if args.strict else max_abs_gate,
        "min_int_match_rate": args.min_int_match_rate,
        "strict": args.strict,
        "rtol": args.rtol,
        "atol": args.atol,
    }


def run_session(session, output_names, feeds, warmup, runs):
    started = time.perf_counter()
    first = session.run(output_names, feeds)
    first_s = time.perf_counter() - started
    for _ in range(warmup):
        session.run(output_names, feeds)
    samples = []
    for _ in range(runs):
        tick = time.perf_counter()
        session.run(output_names, feeds)
        samples.append(time.perf_counter() - tick)
    return first, first_s, samples


def providers_from_profile(session):
    profile_path = Path(session.end_profiling())
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    providers = sorted(
        {
            event.get("args", {}).get("provider")
            for event in events
            if event.get("args", {}).get("provider")
        }
    )
    cpu_ops = sorted(
        {
            event.get("args", {}).get("op_name")
            for event in events
            if event.get("args", {}).get("provider") == "CPUExecutionProvider"
            and event.get("args", {}).get("op_name")
        }
    )
    profile_path.unlink(missing_ok=True)
    return providers, cpu_ops


def make_ixrt_session(model_path, feeds, device_id, ep_lib, cache_dir, fp16):
    ort.register_execution_provider_library(EP_NAME, ep_lib)
    devices = [
        device
        for device in ort.get_ep_devices()
        if device.ep_name == EP_NAME
        and int(device.ep_metadata.get("cuda_device_id", "0")) == device_id
    ]
    if not devices:
        raise RuntimeError(f"未找到 GPU {device_id} 上的 {EP_NAME}")
    options = {
        "device_id": str(device_id),
        "trt_fp16_enable": "1" if fp16 else "0",
        "trt_engine_cache_enable": "1",
        "trt_engine_cache_path": str(cache_dir),
    }
    if model_is_dynamic(model_path, set(feeds)):
        shapes = profile_string(feeds)
        options["trt_profile_min_shapes"] = shapes
        options["trt_profile_opt_shapes"] = shapes
        options["trt_profile_max_shapes"] = shapes
    session_options = ort.SessionOptions()
    session_options.enable_profiling = True
    session_options.profile_file_prefix = str(cache_dir / "ortprofile")
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session_options.add_provider_for_devices(devices[:1], options)
    if hasattr(session_options, "disable_cpu_ep_fallback"):
        session_options.disable_cpu_ep_fallback = True
    started = time.perf_counter()
    session = ort.InferenceSession(str(model_path), sess_options=session_options)
    if hasattr(session, "disable_fallback"):
        session.disable_fallback()
    return session, options, time.perf_counter() - started


def make_cpu_session(model_path):
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    started = time.perf_counter()
    session = ort.InferenceSession(
        str(model_path), sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    return session, time.perf_counter() - started


def run_direct_ixrt(model_path, feeds, fp16):
    import ixrt
    from cuda import cudart

    ctypes.CDLL(IXRT_PLUGIN, mode=ctypes.RTLD_GLOBAL)
    logger = ixrt.Logger(ixrt.Logger.ERROR)
    ixrt.init_libnvinfer_plugins(logger, "")
    builder = ixrt.Builder(logger)
    network = builder.create_network(flags=1 << int(ixrt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = ixrt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(model_path)):
        raise RuntimeError("IxRT 解析 ONNX 失败")
    config = builder.create_builder_config()
    if fp16:
        config.set_flag(ixrt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        shape = tuple(int(dim) for dim in feeds[tensor.name].shape)
        tensor.shape = shape
        profile.set_shape(tensor.name, shape, shape, shape)
    config.add_optimization_profile(profile)
    started = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("IxRT 构建引擎失败")
    runtime = ixrt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    for index in range(engine.num_bindings):
        name = engine.get_binding_name(index)
        if engine.binding_is_input(index):
            shape = context.get_binding_shape(index)
            if any(dim < 0 for dim in shape):
                context.set_input_shape(name, tuple(int(dim) for dim in feeds[name].shape))
    dptrs = []
    outputs = []
    for index in range(engine.num_bindings):
        name = engine.get_binding_name(index)
        dtype = np.dtype(ixrt.nptype(engine.get_binding_dtype(index)))
        shape = tuple(int(dim) for dim in context.get_binding_shape(index))
        if engine.binding_is_input(index):
            host = np.ascontiguousarray(feeds[name].astype(dtype, copy=False))
        elif any(dim < 0 for dim in shape):
            nbytes = int(context.get_max_output_size(name))
            host = np.empty(nbytes // dtype.itemsize, dtype=dtype)
        else:
            host = np.empty(shape, dtype=dtype)
        nbytes = host.nbytes
        err, dptr = cudart.cudaMalloc(nbytes)
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaMalloc {name} 失败: {err}")
        dptrs.append(dptr)
        if engine.binding_is_input(index):
            err, = cudart.cudaMemcpy(dptr, host, nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
            if err != cudart.cudaError_t.cudaSuccess:
                raise RuntimeError(f"H2D {name} 失败: {err}")
        else:
            outputs.append((name, host, shape, dptr, nbytes))
    err, stream = cudart.cudaStreamCreate()
    if not context.execute_async_v2(dptrs, stream):
        raise RuntimeError("IxRT execute_async_v2 失败")
    cudart.cudaStreamSynchronize(stream)
    result = []
    names = []
    for name, host, shape, dptr, nbytes in outputs:
        err, = cudart.cudaMemcpy(host, dptr, nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"D2H {name} 失败: {err}")
        names.append(name)
        count = int(np.prod(shape)) if shape and all(dim >= 0 for dim in shape) else host.size
        result.append(host.reshape(-1)[:count].reshape(shape).copy())
    for dptr in dptrs:
        cudart.cudaFree(dptr)
    cudart.cudaStreamDestroy(stream)
    return names, result, time.perf_counter() - started


def timing_block(create_s, first_s, samples):
    return {
        "session_create_s": create_s,
        "first_run_s": first_s,
        "p50_s": percentile(samples, 50),
        "p95_s": percentile(samples, 95),
        "runs": len(samples),
    }


def check_regression(timing, baseline_path, max_p50_ratio):
    if baseline_path is None:
        return None
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    current = timing["ixrt"]["p50_s"]
    previous = baseline.get("timing", {}).get("ixrt", {}).get("p50_s")
    if current is None or previous in (None, 0):
        return {"ok": False, "error": "历史 JSON 没有 IxRT p50"}
    ratio = current / previous
    return {
        "ok": ratio <= max_p50_ratio,
        "baseline_p50_s": previous,
        "p50_s": current,
        "ratio": ratio,
        "max_p50_ratio": max_p50_ratio,
    }


def print_summary(report):
    print(report["status"], report.get("error", "ok"))
    for item in report.get("accuracy", {}).get("outputs", []):
        if "match_rate" in item:
            metric = f"match_rate={item['match_rate']:.6f} mismatch={item['mismatch_count']}"
        else:
            metric = (
                f"cosine={item.get('cosine')} rel_l2={item.get('rel_l2')} "
                f"max_abs={item.get('max_abs')} nan={item.get('nan')} inf={item.get('inf')}"
            )
        print(f"  {item['name']} {item.get('dtype')} {item.get('shape')} ok={item.get('ok')} {metric}")
    timing = report.get("timing", {}).get("ixrt", {})
    if timing:
        print(
            f"  fallback={report.get('cpu_fallback')} providers={report.get('providers')} "
            f"ixrt_p50_s={timing.get('p50_s')}"
        )


def main():
    parser = argparse.ArgumentParser(description="Compare the IxRT plugin EP with ORT CPU or direct IxRT")
    parser.add_argument("model")
    parser.add_argument("--inputs", default="", help="可选 npz，键名是输入名；省略时按模型 shape 生成")
    parser.add_argument("--input-shapes", default="", help="动态维，例如 images:1x3x640x640")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference", choices=("ort_cpu", "ixrt"), default="ort_cpu")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--strict", action="store_true", help="浮点改用 atol/rtol 逐元素比较")
    parser.add_argument("--min-cosine", type=float, default=None)
    parser.add_argument("--max-rel-l2", type=float, default=None)
    parser.add_argument("--min-int-match-rate", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--json", dest="json_path", default="")
    parser.add_argument("--ep-lib", default=DEFAULT_EP_LIB)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--baseline", default="")
    parser.add_argument("--max-p50-ratio", type=float, default=1.2)
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    feeds = load_feeds(args.inputs) if args.inputs else make_feeds(
        model_path, parse_input_shapes(args.input_shapes), args.seed
    )
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path("/tmp/ort-ep-validate-cache") / model_path.stem
    cache_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model": str(model_path),
        "inputs": summarize_feeds(feeds),
        "reference": args.reference,
        "device_id": args.device_id,
        "gpu": gpu_name(args.device_id),
        "ort_version": ort.__version__,
        "ep_lib": args.ep_lib,
        "fp16": args.fp16,
        "status": "fail",
    }
    exit_code = 1
    session = None
    try:
        if args.reference == "ort_cpu":
            reference_session, reference_create = make_cpu_session(model_path)
            output_names = [item.name for item in reference_session.get_outputs()]
            reference_first, reference_first_s, reference_samples = run_session(
                reference_session, output_names, feeds, args.warmup, args.runs
            )
            del reference_session
            reference_key = "cpu"
        else:
            output_names, reference_first, reference_create = run_direct_ixrt(model_path, feeds, args.fp16)
            reference_first_s = reference_create
            reference_samples = []
            reference_key = "direct_ixrt"

        session, ep_options, ixrt_create = make_ixrt_session(
            model_path, feeds, args.device_id, args.ep_lib, cache_dir, args.fp16
        )
        report["ep_options"] = ep_options
        ixrt_names = [item.name for item in session.get_outputs()]
        if ixrt_names != output_names:
            raise RuntimeError(f"输出名不一致: reference={output_names} ep={ixrt_names}")
        ixrt_first, ixrt_first_s, ixrt_samples = run_session(
            session, ixrt_names, feeds, args.warmup, args.runs
        )
        providers, cpu_ops = providers_from_profile(session)
        output_reports = compare_outputs(reference_first, ixrt_first, output_names, args.rtol, args.atol)
        accurate, criteria = judge(output_reports, args)
        fallback = "CPUExecutionProvider" in providers
        report["criteria"] = criteria
        report["accuracy"] = {"ok": accurate, "outputs": output_reports}
        report["providers"] = providers
        report["cpu_fallback"] = fallback
        report["cpu_fallback_ops"] = cpu_ops
        report["timing"] = {
            reference_key: timing_block(reference_create, reference_first_s, reference_samples),
            "ixrt": timing_block(ixrt_create, ixrt_first_s, ixrt_samples),
        }
        regression = check_regression(report["timing"], args.baseline or None, args.max_p50_ratio)
        if regression is not None:
            report["latency_regression"] = regression
        reasons = []
        if not accurate:
            reasons.append("精度未达到当前参考和精度模式的门槛")
        if fallback:
            reasons.append("出现 CPU 回退")
        if regression is not None and not regression.get("ok", False):
            reasons.append("IxRT p50 相对历史结果退化")
        if reasons:
            report["error"] = "；".join(reasons)
        else:
            report["status"] = "ok"
            exit_code = 0
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        if session is not None:
            del session
            ort.unregister_execution_provider_library(EP_NAME)
        if args.json_path:
            destination = Path(args.json_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(report)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
