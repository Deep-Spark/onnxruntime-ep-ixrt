# IxRT 插件 EP Python wheel

在仓库根目录按照 [构建说明](../README.md#构建) 编译并安装 EP，再打包。

```bash
cd python
python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
```

打包需要 setuptools 和 wheel。默认从 `/usr/local/corex/lib64/libonnxruntime_ep_tensorrt.so` 取库。可通过 `IXRT_PLUGIN_EP_LIBRARY_PATH` 指定另一份已安装的 EP 库。

wheel 包含插件和 Python 加载模块。运行环境需要 CoreX 与 IxRT 运行库，动态链接器应能找到这些库。ONNX Runtime 通过包依赖安装，最低版本为 1.25.0。

```bash
python -m pip install ./dist/onnxruntime_ep_ixrt-*-py3-none-linux_x86_64.whl
export LD_LIBRARY_PATH=/usr/local/corex/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
python ./example_usage/example_usage.py
```

安装包名为 `onnxruntime-ep-ixrt`，应用继续使用 `import onnxruntime_ep_tensorrt as tensorrt_ep`。用 `get_library_path()` 获取插件路径，用 `get_ep_name()` 获取注册名 `TensorRTPluginExecutionProvider`。
