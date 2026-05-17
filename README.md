# Model Inspector 🔍

**Model Inspector** is a powerful, interactive web-based tool designed for ML/DL engineers to visualize, analyze, and profile neural networks across a wide range of frameworks. Whether you are debugging a complex architecture, optimizing for edge deployment, or explaining model behavior to stakeholders, Model Inspector provides the deep-dive insights you need.

## ✨ Key Features

- **Framework Agnostic**: Native support for PyTorch, TensorFlow, ONNX, TFLite, CoreML, GGUF, OpenVINO, NCNN, SafeTensors, PaddlePaddle, and Scikit-Learn.
- **Interactive Architecture Visualization**: Explore model graphs with a responsive UI powered by Cytoscape.js and Dagre.
- **Explainable AI (XAI)**:
  - **GradCAM & Saliency Maps**: Visualize which parts of an image drive the model's predictions.
  - **Attribution Path**: "Light up" the active neural pathways for a specific input.
- **Performance Profiling**:
  - **Benchmark**: Measure latency and throughput directly in the browser.
  - **Compute Estimates**: Detailed per-layer FLOPs and memory footprint analysis.
- **Deep Weight Analysis**:
  - **Sparsity & Histogram**: Inspect weight distributions and identify pruning candidates.
  - **Precision Analysis**: Detect mixed-precision usage and quantization opportunities.
- **Multi-Model Comparison**: Side-by-side metric comparison with an offline, rule-based "AI" report engine.
- **Educational Modes**:
  - **Kids Mode**: Simplified labels and fun emojis for younger learners or non-technical audiences.
  - **Story Mode**: A guided journey through the model's structure.

## 🚀 Quick Start

### Installation

```bash
pip install model-inspector
```

### Usage

Launch the inspector by pointing it to your model file:

```bash
model-inspect model.pt
```

Or open the UI first and use **drag-and-drop** to load models:

```bash
model-inspect
```

### CLI Options

- `-p, --port`: Set the server port (default: 7878).
- `--no-browser`: Do not automatically open the web browser.
- `--input-shape`: Override the auto-detected input shape (e.g., `1,3,224,224`).

## 📁 Supported Formats

| Framework | Extensions |
| :--- | :--- |
| **PyTorch** | `.pt`, `.pth`, `.torchscript`, `.bin` |
| **ONNX** | `.onnx` |
| **TensorFlow** | `.h5`, `.keras`, `.pb`, SavedModel directories |
| **TFLite** | `.tflite` |
| **CoreML** | `.mlmodel`, `.mlpackage` |
| **OpenVINO** | `.xml` (IR format) |
| **GGUF** | `.gguf`, `.ggml` |
| **NCNN** | `.param` |
| **SafeTensors** | `.safetensors` |
| **PaddlePaddle** | `.pdmodel` |
| **Scikit-Learn** | `.pkl`, `.pickle`, `.joblib` |
| **NumPy** | `.npy`, `.npz` |

## 🛠 Tech Stack

- **Backend**: FastAPI, Uvicorn, NumPy, Pillow.
- **Frontend**: Vanilla JS, Cytoscape.js, Dagre, Marked.js (for reports).
- **Optional**: PyTorch, TensorFlow, ONNX Runtime, etc. (depending on the models you wish to load).

## Created By

- Kumar Satyam
- Email: kumarsatyam3135@gmail.com

## 📄 License

This project is licensed under the MIT License.
