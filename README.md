# IxRT 插件执行提供程序

IxRT 插件执行提供程序（EP）实现 ONNX Runtime 1.23.0 引入的 [ORT EP 插件 ABI](https://onnxruntime.ai/docs/reference/ep-abi.html)，通过 CoreX IxRT 加速 ONNX 模型。

插件独立构建为共享库 `libonnxruntime_ep_tensorrt.so`，构建时链接 ONNX Runtime 共享库 `libonnxruntime.so`。

支持 Linux 上的 CoreX IxRT，提供 Debug 和 Release 构建。

## 目录

| 路径 | 说明 |
|------|-------------|
| `CMakeLists.txt` | 插件 EP 与可选单元测试的构建配置。 |
| `src/` | 插件 EP 的 C++ 源码。 |
| `tests/` | 基于 GTest 的单元测试，覆盖基本推理、CUDA Graph 和引擎缓存等功能。 |
| `python/` | Python 包和使用示例，见 [Python 包说明](python/readme.md)。 |
| `tools/` | 精度与时延对比脚本 `validate_model.py`，用同一份输入比较 IxRT 插件和 ORT CPU 或直接 IxRT。 |

## 环境要求

- **ONNX Runtime CPU SDK** 1.25.1（头文件和共享库）
- **CoreX SDK**，需包含 IxRT、IxRT ONNX 解析器和 CoreX 编译器
- **CMake** ≥ 3.25

### 下载 ONNX Runtime

下载脚本固定使用官方 CPU 版 ONNX Runtime 1.25.1。

`.nupkg` 是 NuGet 使用的 ZIP 包。构建插件时，直接从包中提取 ONNX Runtime 的 C/C++ 头文件和 Linux 共享库。

在仓库根目录运行脚本，下载并解包 [官方 Linux x86_64 CPU SDK](https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.25.1)。脚本将原包、头文件和共享库放在 `third_party/onnxruntime-cpu/`。已有完整 SDK 时，脚本会直接复用。

```bash
./third_party/download.sh
export ORT_HOME="$PWD/third_party/onnxruntime-cpu"
```

构建插件时使用 1.25.1 SDK，并传入 `-DORT_HOME="$ORT_HOME"`。实际运行 Python 应用时，可以安装任意 **1.25.0 或更新版本**的 CPU 版 `onnxruntime`，也可以从 [PyPI 下载对应的 CPU wheel](https://pypi.org/project/onnxruntime/#files)。

```bash
python -m pip install 'onnxruntime>=1.25.0'
```

## 构建

### Linux

```bash
export CUDA_HOME=/usr/local/corex
export CMAKE_CUDA_ARCHITECTURES=ivcore11
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DORT_HOME=./third_party/onnxruntime-cpu
cmake --build build --config Release
cmake --install build
```

安装会把 EP 共享库放到 `libixrt.so` 所在目录。本例为 `/usr/local/corex/lib64/libonnxruntime_ep_tensorrt.so`。

> **注意**：`ORT_HOME` 必须包含 `include/` 和 `lib/` 子目录。
> ```
> ORT_HOME/
> ├── include/
> │   ├── onnxruntime_c_api.h
> │   ├── onnxruntime_ep_c_api.h
> │   ├── onnxruntime_cxx_api.h
> │   └── ...
> └── lib/
>     ├── libonnxruntime.so
>     └── ...
> ```

### CMake 选项

| 选项 | 默认值 | 说明 |
|--------|---------|-------------|
| `ORT_HOME` | 自动下载 | ONNX Runtime 软件包路径，包含头文件和共享库。 |
| `CUDA_HOME` | 必填 | CoreX SDK 根目录，也可通过同名环境变量指定。 |
| `CMAKE_CUDA_ARCHITECTURES` | 由构建环境选择 | 目标 CoreX GPU 架构，示例通过环境变量设为 `ivcore11`。 |
| `onnxruntime_ep_tensorrt_BUILD_TESTS` | `OFF` | 构建单元测试，所需的 GTest 会自动获取。 |
| `onnxruntime_ep_tensorrt_OBJECT_CACHE` | `ON` | 检测到 sccache 或 ccache 时启用编译缓存。 |

## 使用方法

按 ORT EP 插件 ABI 的流程使用插件：

1. 向 ORT 环境注册 EP 插件库。
2. 枚举可用的 EP 设备。
3. 将选定设备及 EP 专用选项添加到会话配置。
4. 创建会话并运行模型。
5. 释放使用该插件的所有会话，再注销插件库。

插件沿用 NVIDIA 版的注册名 `TensorRTPluginExecutionProvider` 和库文件名 `libonnxruntime_ep_tensorrt.so`。若应用使用固定库路径，可将两种构建的插件分别部署到各自环境的同一路径。当 ORT 枚举不到 CoreX GPU 时，插件根据 CUDA Runtime 枚举到的真实 GPU 补建设备记录。

### C/C++ API

```cpp
#include "onnxruntime_cxx_api.h"

Ort::InitApi();
Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "MyApp");

// 1. Register the plugin EP library
env.RegisterExecutionProviderLibrary("TensorRTPluginExecutionProvider", "/usr/local/corex/lib64/libonnxruntime_ep_tensorrt.so");

// 2. Find the EP device
auto all_devices = env.GetEpDevices();
std::vector<Ort::ConstEpDevice> trt_devices;
for (const auto& d : all_devices) {
  if (std::string(d.EpName()) == "TensorRTPluginExecutionProvider") {
    trt_devices.push_back(d);
    break;
  }
}

// 3. Create session with EP options
Ort::SessionOptions session_options;
std::unordered_map<std::string, std::string> ep_options = {
  {"trt_fp16_enable", "1"},
  {"trt_engine_cache_enable", "1"},
  {"trt_engine_cache_path", "./cache"},
};
session_options.AppendExecutionProvider_V2(env, trt_devices, ep_options);

// 4. Run inference
Ort::Session session(env, "model.onnx", session_options);
auto outputs = session.Run(Ort::RunOptions{}, input_names, inputs, num_inputs, output_names, num_outputs);

// 5. Unregister (after all sessions are released)
session = Ort::Session{nullptr};  // release session first
env.UnregisterExecutionProviderLibrary("TensorRTPluginExecutionProvider");
```

### Python

Python 使用 CPU 版 `onnxruntime` 加载安装好的 EP 共享库。

```python
import numpy as np
import onnxruntime as ort

# 1. Register the plugin EP library
ep_lib_path = "/usr/local/corex/lib64/libonnxruntime_ep_tensorrt.so"
ep_name = "TensorRTPluginExecutionProvider"
ort.register_execution_provider_library(ep_name, ep_lib_path)

# 2. Select an EP device
all_devices = ort.get_ep_devices()
trt_devices = [d for d in all_devices if d.ep_name == ep_name]

# 3. Create session with EP options
sess_options = ort.SessionOptions()
ep_options = {
    "trt_fp16_enable": "1",
    "trt_engine_cache_enable": "1",
}
sess_options.add_provider_for_devices(trt_devices, ep_options)

# 4. Run inference
session = ort.InferenceSession("model.onnx", sess_options=sess_options)
output = session.run([], {"input": input_data})

# 5. Unregister
del session
ort.unregister_execution_provider_library(ep_name)
```

### 从 CUDA EP 迁移到 IxRT EP

#### NVIDIA 环境使用内置 CUDA EP

应用直接创建 ORT 会话时，通过 `providers` 选择 CUDA EP。

```python
import onnxruntime as ort

session = ort.InferenceSession(
    "model.onnx",
    providers=[("CUDAExecutionProvider", {"device_id": 0})],
)
```

#### CoreX 环境使用外部 IxRT EP

应用直接创建 ORT 会话时，注册插件库，再把 IxRT EP 设备添加到会话配置。

```python
import onnxruntime as ort

ep_name = "TensorRTPluginExecutionProvider"
ort.register_execution_provider_library(ep_name, "/usr/local/corex/lib64/libonnxruntime_ep_tensorrt.so")
device_id = 0
devices = [
    d for d in ort.get_ep_devices()
    if d.ep_name == ep_name
    and int(d.ep_metadata["cuda_device_id"]) == device_id
]
if not devices:
    raise RuntimeError(f"未找到 IxRT EP 的 GPU {device_id}")

options = ort.SessionOptions()
options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
options.add_provider_for_devices(devices[:1], {})
session = ort.InferenceSession("model.onnx", sess_options=options)
session.disable_fallback()
```

示例选择 CUDA 逻辑 GPU 0。验证时可开启 ORT profiling，确认执行事件中的 `provider` 为 `TensorRTPluginExecutionProvider`。

### 用 `onnxruntime_perf_test` 快速验证

使用 ORT 的 `onnxruntime_perf_test` 运行一次推理，验证插件能否加载并运行模型。

```bash
onnxruntime_perf_test \
  --plugin_ep_libs "TensorRTPluginExecutionProvider|/usr/local/corex/lib64/libonnxruntime_ep_tensorrt.so" \
  --plugin_eps TensorRTPluginExecutionProvider \
  -r 1 path/to/model.onnx
```

## 执行提供程序选项

创建会话时以字符串键值对传入选项。CoreX 插件沿用 `trt_*` 选项名。

| 选项 | 类型 | 默认值 | 说明 |
|--------|------|---------|-------------|
| `device_id` | int | `0` | CUDA 设备 ID。 |
| `trt_fp16_enable` | bool | `0` | 允许构建器选用 FP16 内核。 |
| `trt_int8_enable` | bool | `0` | 允许构建器根据已提供的张量动态范围选用 INT8 内核。 |
| `trt_bf16_enable` | bool | `0` | 允许构建器选用 BF16 内核。 |
| `trt_int8_calibration_table_name` | string | `""` | 已有 INT8 校准表的路径，用于提供张量动态范围。 |
| `trt_int8_use_native_calibration_table` | bool | `0` | 按原生文本格式读取指定的校准表。仅在启用 INT8 且指定校准表时生效。能读取校准表并不保证 IxRT 选用 INT8 内核。 |
| `trt_engine_cache_enable` | bool | `0` | 启用引擎缓存。 |
| `trt_engine_cache_path` | string | `""` | 引擎缓存目录。 |
| `trt_engine_cache_prefix` | string | `""` | 引擎缓存文件名前缀。 |
| `trt_dump_subgraphs` | bool | `0` | 将子图导出为文件，供调试使用。 |
| `trt_context_memory_sharing_enable` | bool | `0` | 在子图之间共享上下文内存。 |
| `trt_layer_norm_fp32_fallback` | bool | `0` | 启用 FP16 或 BF16 时，为匹配到的 LayerNorm 中的 Pow、Reduce 层请求 FP32 精度。 |
| `trt_timing_cache_enable` | bool | `0` | 启用计时缓存以加快引擎构建。 |
| `trt_timing_cache_path` | string | `""` | 保存和读取计时缓存的目录。 |
| `trt_detailed_build_log` | bool | `0` | 输出详细的引擎构建日志。 |
| `trt_extra_plugin_lib_paths` | string | `""` | 额外插件库的路径，以分号分隔。 |
| `trt_profile_min_shapes` | string | `""` | 优化配置中的最小输入形状，例如 `input:1x3x224x224`。 |
| `trt_profile_max_shapes` | string | `""` | 优化配置中的最大输入形状。 |
| `trt_profile_opt_shapes` | string | `""` | 优化配置中的最优输入形状。 |
| `trt_cuda_graph_enable` | bool | `0` | 启用 CUDA Graph 捕获和重放。 |
| `trt_op_types_to_exclude` | string | `""` | 指定跳过插件加速的算子类型。 |

### INT8 量化

使用 ONNX Runtime 的 `onnxruntime.quantization.quantize_static()` 和代表性样本离线校准，导出对称 INT8 Q/DQ ONNX 模型。应使用 `QuantFormat.QDQ`、`QuantType.QInt8`，并为激活和权重开启对称量化，使零点为 0。具体数据读取和导出接口见 [ONNX Runtime 量化文档](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)。

Q/DQ 模型随图提供量化参数，直接交给 IxRT 插件运行即可。IxRT 插件不提供从样本生成校准表的接口。上表的校准表选项用于加载已有的动态范围。实际执行精度取决于模型和 IxRT 选择的内核。

## 精度验证

`tools/validate_model.py` 用同一份输入比较 IxRT 插件和参考结果。参考可以是 ORT CPU，也可以是直接调用 IxRT。插件会话设置 `session.disable_cpu_ep_fallback=1`，并用 profiling 确认没有节点落到 `CPUExecutionProvider`。

依赖：

```bash
python -m pip install 'onnxruntime>=1.25.0' onnx numpy
```

`--reference ixrt` 还需要容器里的 `ixrt` 和 `cuda-python`。

不传 `--inputs` 时，脚本按模型输入 shape 和 `--seed` 生成输入。动态维默认填 1，也可以用 `--input-shapes` 指定，例如 `images:1x3x640x640`。动态模型会按实际输入设置 `trt_profile_min_shapes`、`trt_profile_opt_shapes` 和 `trt_profile_max_shapes`。

任何模式都要求 shape、dtype 一致，输出没有 NaN 或 Inf，并且没有 CPU 回退。浮点看余弦和相对 L2 误差，整数和布尔看一致率，不对下标算余弦。

| 参考 | 精度 | 浮点通过条件 | 整数通过条件 |
|------|------|----------------|--------------|
| `ixrt` | 与 `--fp16` 相同 | 余弦 ≥ 0.99999，且相对 L2 ≤ 1e-4 或最大绝对误差 ≤ 1e-4 | 一致率 1 |
| `ort_cpu` | FP32 | 余弦 ≥ 0.9999，且相对 L2 ≤ 1e-3 | `--min-int-match-rate`，默认 1 |
| `ort_cpu` | FP16 | 余弦 ≥ 0.999，且相对 L2 ≤ 0.02 | `--min-int-match-rate`，默认 1 |

`--min-cosine`、`--max-rel-l2` 和 `--min-int-match-rate` 可以覆盖默认门槛。`--strict` 改为用 `--atol`、`--rtol` 做逐元素比较。指定 `--baseline` 时，IxRT 的 p50 还不能超过历史值的 `--max-p50-ratio`（默认 1.2）。退出码 `0` 表示通过。`--json` 可省略，省略时只在终端打印汇总。

和 ORT CPU 比 FP32：

```bash
python tools/validate_model.py path/to/model.onnx \
  --inputs inputs.npz \
  --ep-lib ./build/libonnxruntime_ep_tensorrt.so \
  --json report.json
```

和 ORT CPU 比 FP16：

```bash
python tools/validate_model.py path/to/model.onnx \
  --inputs inputs.npz \
  --fp16 \
  --json report-fp16.json
```

和直接 IxRT 比，用来区分插件接入误差和 IxRT 自身误差。ORT CPU 无法加载的自定义插件模型也用这个参考：

```bash
python tools/validate_model.py path/to/model.onnx \
  --inputs inputs.npz \
  --reference ixrt \
  --fp16
```

含 ArgMax 或 TopK、允许少量下标翻转时，可以放宽整数一致率：

```bash
python tools/validate_model.py path/to/model.onnx \
  --inputs inputs.npz \
  --fp16 \
  --min-int-match-rate 0.995
```

常用参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--inputs` | 空 | 输入 `.npz`。省略时按模型 shape 生成。 |
| `--input-shapes` | 空 | 动态输入 shape，例如 `images:1x3x640x640`。 |
| `--seed` | `0` | 自动生成输入的随机种子。 |
| `--reference` | `ort_cpu` | `ort_cpu` 或 `ixrt`。 |
| `--json` | 空 | 结果 JSON 路径。省略时只打印汇总。 |
| `--ep-lib` | `/usr/local/corex/lib64/libonnxruntime_ep_tensorrt.so` | IxRT 插件库路径。 |
| `--device-id` | `0` | CUDA 设备 ID。 |
| `--fp16` | 关闭 | 设置 `trt_fp16_enable=1`。直接 IxRT 参考同样使用 FP16。 |
| `--strict` | 关闭 | 浮点改为逐元素 `atol + rtol * |参考值|`。 |
| `--rtol` | `1e-4` | 只在 `--strict` 时作为通过条件。 |
| `--atol` | `1e-5` | 只在 `--strict` 时作为通过条件。 |
| `--min-cosine` | 按参考和精度选择 | 浮点余弦下限。 |
| `--max-rel-l2` | 按参考和精度选择 | 浮点相对 L2 上限。 |
| `--min-int-match-rate` | `1` | 整数和布尔输出的最低一致率。 |
| `--warmup` | `5` | 正式计时前的预热次数。 |
| `--runs` | `20` | 正式计时次数。 |
| `--cache-dir` | `/tmp/ort-ep-validate-cache/<模型名>` | 引擎缓存目录。 |
| `--baseline` | 空 | 上一次 JSON，用于比较 IxRT p50。 |
| `--max-p50-ratio` | `1.2` | 允许的 p50 相对历史值的上限。 |

终端和 JSON 都会给出每个输出的 `cosine`、`rel_l2`、`max_abs`、`nan`、`inf`，或整数输出的 `match_rate`。`providers` 和 `cpu_fallback` 说明实际执行位置。

## 构建和运行测试

单元测试覆盖基本推理、动态形状、多线程、引擎缓存、CUDA Graph 捕获与重放，以及 TRT 插件自定义算子。

### 启用测试构建

```bash
export CUDA_HOME=/usr/local/corex
export CMAKE_CUDA_ARCHITECTURES=ivcore11
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug \
  -DORT_HOME=./third_party/onnxruntime-cpu \
  -Donnxruntime_ep_tensorrt_BUILD_TESTS=ON
cmake --build build --config Debug
cmake --install build
```

### 运行测试

将环境变量 `TRT_EP_LIBRARY_PATH` 指向已安装的 EP 插件库，然后使用 CTest 或直接运行测试程序。

```bash
# Via CTest
cd build
export TRT_EP_LIBRARY_PATH=/usr/local/corex/lib64/libonnxruntime_ep_tensorrt.so
ctest --output-on-failure

# Or run the test binary directly
./trt_ep_tests
```

### 测试用例

| 用例 | 说明 |
|------|-------------|
| `FunctionTest` | 验证简单 Add 模型的基本推理。 |
| `TestSessionOutputs_MultipleOutputs` | 验证多输出模型的输出数量。 |
| `TestSessionOutputs_UnusedNodeOutput` | 验证含未使用节点输出的模型。 |
| `DDSOutputTest` | 验证数据依赖形状（DDS）的推理。 |
| `MultiThreadInference` | 验证多个线程共用一个会话进行推理。 |
| `MnistModelTest` | 验证 MNIST 模型的端到端推理。 |
| `EngineCacheTest` | 使用 `trt_engine_cache_enable` 验证引擎缓存。 |
| `SequentialRuns` | 通过多次顺序运行验证稳定性。 |
| `DynamicInputShapes` | 验证利用优化配置支持动态输入形状。 |
| `TRTPluginsCustomOpTest` | 验证 TRT 插件自定义算子的注册。 |
| `BasicCudaGraph` | 验证 CUDA Graph 捕获、重放和原地更新输入。 |
| `WithoutCudaGraph` | 验证关闭 CUDA Graph 时的基准推理。 |
| `MultipleReplays` | 通过多次 CUDA Graph 重放验证稳定性。 |

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE)。
