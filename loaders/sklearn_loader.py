"""
Scikit-learn / pickle loader — inspects .pkl, .pickle, .joblib, and .skops files.

Works with any Python object that can be unpickled: scikit-learn estimators,
pipelines, XGBoost/LightGBM models saved with sklearn API, etc.
"""

import io
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_load(path: str) -> Any:
    """Load a pickle / joblib file, trying joblib first for safety."""
    # Try joblib (handles numpy memmaps and compressed files)
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        pass
    # Plain pickle
    with open(path, "rb") as f:
        return pickle.load(f)


def _estimator_type(obj: Any) -> str:
    """Return a short, canonical layer type for a sklearn-style estimator."""
    cls = type(obj).__name__
    cls_lower = cls.lower()
    if "forest" in cls_lower or "tree" in cls_lower:
        return "DecisionTree"
    if "boost" in cls_lower or "gbm" in cls_lower or "gbr" in cls_lower:
        return "GradientBoost"
    if "svm" in cls_lower or "svc" in cls_lower or "svr" in cls_lower:
        return "SVM"
    if "logistic" in cls_lower or "linear" in cls_lower:
        return "Linear"
    if "mlp" in cls_lower or "neural" in cls_lower:
        return "MLP"
    if "kmeans" in cls_lower or "cluster" in cls_lower:
        return "Clustering"
    if "pca" in cls_lower or "decompos" in cls_lower:
        return "Decomposition"
    if "scaler" in cls_lower or "normaliz" in cls_lower:
        return "Norm"
    if "embed" in cls_lower:
        return "Embedding"
    if "pipeline" in cls_lower:
        return "Pipeline"
    return cls


def _count_params(obj: Any) -> int:
    """Rough parameter count for an sklearn estimator."""
    try:
        # Neural network MLP
        if hasattr(obj, "coefs_"):
            return sum(w.size for w in obj.coefs_) + sum(b.size for b in obj.intercepts_)
        # Linear models
        if hasattr(obj, "coef_"):
            c = obj.coef_
            n = c.size if hasattr(c, "size") else len(c)
            b = getattr(obj, "intercept_", None)
            if b is not None and hasattr(b, "size"):
                n += b.size
            return int(n)
        # Tree-based: count nodes
        if hasattr(obj, "tree_"):
            return int(obj.tree_.node_count)
        if hasattr(obj, "estimators_"):
            return sum(_count_params(e) for e in
                       (obj.estimators_.ravel() if hasattr(obj.estimators_, "ravel")
                        else obj.estimators_))
    except Exception:
        pass
    return 0


def _dtype_of(obj: Any) -> str:
    """Infer the dominant weight dtype."""
    try:
        if hasattr(obj, "coefs_") and obj.coefs_:
            return str(obj.coefs_[0].dtype)
        if hasattr(obj, "coef_"):
            return str(np.asarray(obj.coef_).dtype)
        if hasattr(obj, "feature_importances_"):
            return str(obj.feature_importances_.dtype)
    except Exception:
        pass
    return "float64"


def _build_pipeline_nodes(
    estimator: Any,
) -> Tuple[List[LayerNode], List[Tuple[str, str]]]:
    """Recursively expand sklearn Pipeline steps into graph nodes."""
    nodes: List[LayerNode] = []
    edges: List[Tuple[str, str]] = []

    def _add(obj: Any, prefix: str = ""):
        idx = len(nodes)
        node_id = f"estimator_{idx}"
        cls = type(obj).__name__
        layer_type = _estimator_type(obj)
        cat = layer_category(layer_type)
        params = _count_params(obj)

        # Pipeline: recurse into steps
        if hasattr(obj, "steps"):
            for step_name, step_obj in obj.steps:
                _add(step_obj, prefix=f"{prefix}{step_name}.")
            return

        # FeatureUnion / ColumnTransformer: recurse into transformers
        if hasattr(obj, "transformers"):
            for t_name, t_obj, _ in obj.transformers:
                if t_obj != "drop" and t_obj != "passthrough":
                    _add(t_obj, prefix=f"{prefix}{t_name}.")
            return

        # Ensemble: show just the top-level meta-estimator
        try:
            params_dict = obj.get_params(deep=False)
        except Exception:
            params_dict = {}

        nodes.append(LayerNode(
            id=node_id,
            name=f"{prefix}{cls}",
            layer_type=layer_type,
            category=cat,
            input_shapes=[],
            output_shapes=[],
            total_params=params,
            trainable_params=params,
            activation=None,
            details={
                k: str(v)[:80] for k, v in params_dict.items()
                if not callable(v)
            },
        ))

        if len(nodes) > 1:
            prev_id = f"estimator_{len(nodes) - 2}"
            edges.append((prev_id, node_id))

    _add(estimator)
    return nodes, edges


class SKLearnLoader(BaseLoader):
    """Loads scikit-learn / pickle / joblib model files."""

    def __init__(self):
        self.path: str = ""
        self.model_name: str = ""
        self._model: Any = None

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        self.path = path
        self.model_name = Path(path).stem
        self._model = _safe_load(path)

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        model = self._model
        nodes, edges = _build_pipeline_nodes(model)

        if not nodes:
            # Fallback — single node for any object
            nodes = [LayerNode(
                id="model_0",
                name=type(model).__name__,
                layer_type=_estimator_type(model),
                category="other",
                input_shapes=[], output_shapes=[],
                total_params=_count_params(model),
                trainable_params=_count_params(model),
                activation=None,
                details={},
            )]

        total_params = sum(n.total_params for n in nodes)
        weight_dtype = _dtype_of(model)
        file_mb = os.path.getsize(self.path) / (1024 ** 2)

        # Framework label
        cls_name = type(model).__module__.split(".")[0]
        framework = {
            "sklearn": "scikit-learn",
            "xgboost": "XGBoost",
            "lightgbm": "LightGBM",
            "catboost": "CatBoost",
        }.get(cls_name, cls_name)

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework=framework,
            model_name=self.model_name,
            total_params=total_params,
            trainable_params=total_params,
            model_size_mb=round(file_mb, 2),
            input_shape=[],
            output_shape=[],
            weight_dtype=weight_dtype,
        )

    # ------------------------------------------------------------------
    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        if self._model is None:
            raise RuntimeError("Model not loaded.")
        try:
            # Flatten image and try predict
            x = image.reshape(1, -1).astype(np.float32)
            pred = self._model.predict(x)
            return {
                "output_0": {
                    "shape": list(pred.shape),
                    "stats": {
                        "min": round(float(pred.min()), 4),
                        "max": round(float(pred.max()), 4),
                        "mean": round(float(pred.mean()), 4),
                        "std": round(float(pred.std()), 4),
                    },
                }
            }
        except Exception as e:
            raise RuntimeError(
                f"Inference failed — this model expects tabular input, "
                f"not an image. Error: {e}"
            ) from e

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        raise NotImplementedError("Feature maps are not available for scikit-learn models.")

    def get_weight_connections(self, attribution_scores: dict) -> list:
        return []
