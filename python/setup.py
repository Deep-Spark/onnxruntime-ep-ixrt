import os
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.dist import Distribution

script_dir = Path(__file__).resolve().parent
package = "onnxruntime_ep_tensorrt"
library_name = "libonnxruntime_ep_tensorrt.so"
library_dir = script_dir / package
library_path = Path(os.environ.get(
    "IXRT_PLUGIN_EP_LIBRARY_PATH", f"/usr/local/corex/lib64/{library_name}"
))
if not library_path.is_file():
    raise SystemExit(f"Build and install the native IxRT EP first: {library_path}")
shutil.copyfile(library_path, library_dir / library_name)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        # The plugin uses the ORT C ABI and does not link to CPython.
        return "py3", "none", platform


setup(
    name="onnxruntime-ep-ixrt",
    packages=[package],
    package_data={package: [library_name]},
    distclass=BinaryDistribution,
    cmdclass={"bdist_wheel": PlatformWheel},
    description="ONNX Runtime IxRT plugin execution provider for CoreX",
    python_requires=">=3.8",
    install_requires=["onnxruntime>=1.25.0"],
)
