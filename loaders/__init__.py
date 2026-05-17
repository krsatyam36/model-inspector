from pathlib import Path
from typing import Union

from .base import BaseLoader, ModelGraph, LayerNode

# ── Always-available loaders (core dependencies) ────────────────────────────
from .pytorch_loader import PyTorchLoader
from .safetensors_loader import SafeTensorsLoader  # pure-Python header parse
from .gguf_loader import GGUFLoader                # pure-Python binary parse
from .openvino_loader import OpenVINOLoader        # pure-Python XML parse
from .ncnn_loader import NCNNLoader                # pure-Python .param parse
from .numpy_loader import NumpyLoader              # numpy is a core dep
from .sklearn_loader import SKLearnLoader          # stdlib pickle, optional sklearn

# ── Optional loaders (import guarded — missing library → None) ───────────────
try:
    from .onnx_loader import ONNXLoader
except ImportError:
    ONNXLoader = None  # type: ignore[assignment,misc]

try:
    from .tf_loader import TensorFlowLoader
except ImportError:
    TensorFlowLoader = None  # type: ignore[assignment,misc]

try:
    from .tflite_loader import TFLiteLoader
except ImportError:
    TFLiteLoader = None  # type: ignore[assignment,misc]

try:
    from .coreml_loader import CoreMLLoader
except ImportError:
    CoreMLLoader = None  # type: ignore[assignment,misc]

try:
    from .paddle_loader import PaddleLoader
except ImportError:
    PaddleLoader = None  # type: ignore[assignment,misc]

__all__ = [
    "BaseLoader", "ModelGraph", "LayerNode",
    "PyTorchLoader", "ONNXLoader", "TensorFlowLoader",
    "SafeTensorsLoader", "GGUFLoader", "TFLiteLoader", "CoreMLLoader",
    "OpenVINOLoader", "NCNNLoader", "PaddleLoader", "SKLearnLoader",
    "NumpyLoader",
    "auto_load",
]

# Extension → loader class  (order matters for ambiguous extensions)
# Values are class objects or None (unavailable).
def _ext_map():
    m = {
        # PyTorch
        ".pt":           PyTorchLoader,
        ".pth":          PyTorchLoader,
        ".torchscript":  PyTorchLoader,
        # SafeTensors (pure-Python)
        ".safetensors":  SafeTensorsLoader,
        # GGUF (pure-Python)
        ".gguf":         GGUFLoader,
        ".ggml":         GGUFLoader,
        # OpenVINO IR (pure-Python XML)
        ".xml":          OpenVINOLoader,
        # NCNN (pure-Python .param)
        ".param":        NCNNLoader,
        # NumPy
        ".npy":          NumpyLoader,
        ".npz":          NumpyLoader,
        # Pickle / scikit-learn
        ".pkl":          SKLearnLoader,
        ".pickle":       SKLearnLoader,
        ".joblib":       SKLearnLoader,
    }
    # Optional loaders — only register if available
    if ONNXLoader is not None:
        m[".onnx"] = ONNXLoader
    if TensorFlowLoader is not None:
        m[".h5"] = TensorFlowLoader
        m[".keras"] = TensorFlowLoader
        m[".pb"] = TensorFlowLoader
    if TFLiteLoader is not None:
        m[".tflite"] = TFLiteLoader
    if CoreMLLoader is not None:
        m[".mlmodel"] = CoreMLLoader
        m[".mlpackage"] = CoreMLLoader
    if PaddleLoader is not None:
        m[".pdmodel"] = PaddleLoader
    return m


def auto_load(path: str) -> BaseLoader:
    """Detect model format and return the appropriate loaded loader."""
    p = Path(path)
    ext_map = _ext_map()

    # ── Directory ────────────────────────────────────────────────────────
    if p.is_dir():
        if p.suffix.lower() == ".mlpackage" and CoreMLLoader is not None:
            loader = CoreMLLoader()
            loader.load(path)
            return loader
        if any(p.glob("*.xml")):
            loader = OpenVINOLoader()
            loader.load(path)
            return loader
        if PaddleLoader is not None and any(p.glob("*.pdmodel")):
            loader = PaddleLoader()
            loader.load(path)
            return loader
        if TensorFlowLoader is not None:
            loader = TensorFlowLoader()
            loader.load(path)
            return loader
        raise ValueError(f"Could not identify model format in directory: {path}")

    ext = p.suffix.lower()

    # ── .bin: ambiguous — SafeTensors vs PyTorch HuggingFace weights ─────
    if ext == ".bin":
        try:
            from .safetensors_loader import _read_header
            _read_header(path)   # raises if not a SafeTensors file
            loader = SafeTensorsLoader()
            loader.load(path)
            return loader
        except Exception:
            pass
        loader = PyTorchLoader()
        loader.load(path)
        return loader

    # ── Exact extension match ─────────────────────────────────────────────
    if ext in ext_map:
        LoaderClass = ext_map[ext]
        loader = LoaderClass()
        loader.load(path)
        return loader

    # ── Unknown extension: probe in priority order ────────────────────────
    probe_order = [
        PyTorchLoader,
        *([] if ONNXLoader is None else [ONNXLoader]),
        SafeTensorsLoader,
        GGUFLoader,
        *([] if TFLiteLoader is None else [TFLiteLoader]),
        *([] if TensorFlowLoader is None else [TensorFlowLoader]),
        SKLearnLoader,
    ]
    errors = []
    for LoaderClass in probe_order:
        try:
            loader = LoaderClass()
            loader.load(path)
            return loader
        except Exception as e:
            errors.append(f"{LoaderClass.__name__}: {e}")

    raise ValueError(
        f"Could not load model from '{path}'.\n" + "\n".join(errors)
    )
