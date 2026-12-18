"""Classic lightweight ML router for Tier 1 escalation decisions.

Uses calibrated scikit-learn Logistic Regression when available, with a small pure
NumPy logistic fallback so the module remains locally testable without optional ML wheels.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "retrieval_margin",
    "query_length",
    "task_type_code",
    "lexical_overlap",
    "token_count",
)

_TASK_CODES = {
    "general": 0.0,
    "code": 1.0,
    "qa": 2.0,
    "policy": 3.0,
    "retrieval": 4.0,
    "math": 5.0,
    "ops": 6.0,
}
_HARD_SIGNALS = (
    "concurrency",
    "deadlock",
    "sql injection",
    "exploit",
    "race",
    "crypto",
    "hard",
)


@dataclass(frozen=True)
class RouterFeatures:
    retrieval_margin: float
    query_length: float
    task_type_code: float
    lexical_overlap: float
    token_count: float

    def as_vector(self) -> list[float]:
        return [float(getattr(self, name)) for name in FEATURE_NAMES]


def _task_code(task_type: str) -> float:
    key = str(task_type or "general").strip().lower()
    if key in _TASK_CODES:
        return _TASK_CODES[key]
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return float(7 + (digest[0] % 7))


def _infer_task_type(prompt: str) -> str:
    lower = prompt.lower()
    if any(word in lower for word in ("policy", "conflict", "compliance", "regulation")):
        return "policy"
    if any(
        word in lower
        for word in ("code", "function", "parse", "python", "bug", "concurrency", "deadlock")
    ):
        return "code"
    if any(word in lower for word in ("lookup", "what is", "which", "port", "explain", "task")):
        return "qa"
    return "general"


def extract_features(
    prompt: str,
    retrieval_margin: float = 0.0,
    task_type: str = "general",
    lexical_overlap: float = 0.0,
    token_count: int | float | None = None,
) -> list[float]:
    """Deterministic feature vector for the Tier 1 router."""
    words = re.findall(r"\w+", prompt.lower())
    query_length = float(max(1, len(words)))
    tokens = float(token_count) if token_count is not None else float(max(1, len(words)))
    margin = min(1.0, max(0.0, float(retrieval_margin)))
    overlap = min(1.0, max(0.0, float(lexical_overlap)))
    resolved_task = task_type
    if not resolved_task or str(resolved_task).strip().lower() in ("general", "auto"):
        resolved_task = _infer_task_type(prompt)
    return RouterFeatures(
        retrieval_margin=margin,
        query_length=query_length,
        task_type_code=_task_code(resolved_task),
        lexical_overlap=overlap,
        token_count=tokens,
    ).as_vector()


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


class SklearnLogRegRouter:
    """Calibrated logistic-regression router with a NumPy fallback."""

    def __init__(self, confidence_cutoff: float = 0.72, C: float = 1.0) -> None:
        self.confidence_cutoff = confidence_cutoff
        self.C = C
        self.feature_names = list(FEATURE_NAMES)
        self.backend = "untrained"
        self.model: Any | None = None
        self._coef: list[float] = []
        self._intercept: float = 0.0
        self._constant_probability: float | None = None
        self._n_samples = 0

    @staticmethod
    def _positive_proba(probabilities: Sequence[float], classes: Sequence[Any]) -> float:
        class_list = list(classes)
        if 1 in class_list:
            return float(probabilities[class_list.index(1)])
        if "1" in class_list:
            return float(probabilities[class_list.index("1")])
        return float(probabilities[-1]) if probabilities else 0.0

    def _fit_numpy(self, X: np.ndarray, y: np.ndarray) -> None:
        n_features = X.shape[1]
        weights = np.zeros(n_features, dtype=np.float64)
        bias = 0.0
        learning_rate = 0.15
        l2 = 0.01
        for _ in range(400):
            logits = X @ weights + bias
            preds = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
            error = preds - y
            grad_w = (X.T @ error) / max(1, len(y)) + l2 * weights
            grad_b = float(error.mean())
            weights -= learning_rate * grad_w
            bias -= learning_rate * grad_b
        self._coef = [float(v) for v in weights]
        self._intercept = float(bias)
        self.backend = "numpy_logreg_fallback"
        self.model = None

    def fit(self, X: Sequence[Sequence[float]] | np.ndarray, y: Sequence[int] | np.ndarray):
        features = np.asarray(X, dtype=np.float64)
        labels = np.asarray(y, dtype=np.int64)
        if features.ndim != 2 or features.shape[0] != labels.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if features.shape[0] == 0:
            raise ValueError("Cannot fit router with zero samples")
        self._n_samples = int(features.shape[0])
        unique = np.unique(labels)
        if len(unique) < 2:
            self._constant_probability = float(unique[0]) if len(unique) else 0.5
            self.backend = "constant"
            self.model = None
            self._coef = [0.0] * features.shape[1]
            self._intercept = 0.0
            return self
        self._constant_probability = None
        try:
            import sklearn
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.linear_model import LogisticRegression
        except ImportError:
            self._fit_numpy(features, labels)
            return self

        def _make_base() -> Any:
            major, minor = (int(part) for part in sklearn.__version__.split(".")[:2])
            if (major, minor) >= (1, 10):
                return LogisticRegression(max_iter=1000, alpha=1.0 / self.C, random_state=0)
            return LogisticRegression(max_iter=1000, C=self.C, random_state=0)

        base = _make_base()
        min_class = int(np.bincount(labels).min())
        if features.shape[0] >= 8 and min_class >= 2:
            try:
                model = CalibratedClassifierCV(base, method="sigmoid", cv=2).fit(features, labels)
                self.backend = "sklearn_logreg_calibrated"
            except Exception:
                model = _make_base().fit(features, labels)
                self.backend = "sklearn_logreg"
        else:
            model = base.fit(features, labels)
            self.backend = "sklearn_logreg"
        self.model = model
        if hasattr(model, "coef_"):
            self._coef = [float(v) for v in np.asarray(model.coef_).reshape(-1)]
            self._intercept = float(np.asarray(model.intercept_).reshape(-1)[0])
        elif hasattr(model, "calibrated_classifiers_"):
            coefs = []
            intercepts = []
            for calibrated in model.calibrated_classifiers_:
                estimator = getattr(calibrated, "estimator", None) or getattr(
                    calibrated, "base_estimator", None
                )
                if estimator is not None and hasattr(estimator, "coef_"):
                    coefs.append(np.asarray(estimator.coef_).reshape(-1))
                    intercepts.append(float(np.asarray(estimator.intercept_).reshape(-1)[0]))
            if coefs:
                self._coef = [float(v) for v in np.mean(coefs, axis=0)]
                self._intercept = float(np.mean(intercepts))
        return self

    @staticmethod
    def _record_label(record: dict[str, Any]) -> int:
        if "label" in record and record["label"] is not None:
            return 1 if bool(record["label"]) else 0
        for key in ("accepted", "student_correct", "verified", "correct", "easy"):
            if key in record and record[key] is not None:
                return 1 if bool(record[key]) else 0
        if "escalated" in record:
            return 0 if bool(record["escalated"]) else 1
        tier = str(record.get("tier") or record.get("model_tier") or "student").lower()
        return 0 if tier in ("teacher", "tier3") else 1

    def fit_records(self, records: Iterable[dict[str, Any]]) -> SklearnLogRegRouter:
        X: list[list[float]] = []
        y: list[int] = []
        for record in records:
            prompt = str(record.get("prompt") or record.get("raw_prompt") or "")
            context = str(record.get("context") or "")
            features = extract_features(
                f"{prompt} {context}".strip(),
                retrieval_margin=float(record.get("retrieval_margin", 0.0) or 0.0),
                task_type=str(record.get("task_type", "general")),
                lexical_overlap=float(record.get("lexical_overlap", 0.0) or 0.0),
                token_count=record.get("token_count") or record.get("prompt_tokens"),
            )
            X.append(features)
            y.append(self._record_label(record))
        return self.fit(X, y)

    def fit_from_ledger(self, ledger: Any, tenant_id: str | None = None) -> SklearnLogRegRouter:
        rows: list[dict[str, Any]] = []
        if hasattr(ledger, "training_rows"):
            try:
                rows = list(ledger.training_rows(tenant_id=tenant_id))
            except TypeError:
                rows = list(ledger.training_rows())
        elif hasattr(ledger, "recent"):
            rows = list(ledger.recent(limit=1000, tenant_id=tenant_id))
        return self.fit_records(rows)

    def predict_easy_probability(
        self,
        prompt: str,
        context: str = "",
        retrieval_margin: float = 0.0,
        task_type: str = "general",
        lexical_overlap: float = 0.0,
    ) -> float:
        if self.backend == "constant" and self._constant_probability is not None:
            return float(self._constant_probability)
        features = extract_features(
            f"{prompt} {context}".strip(),
            retrieval_margin=retrieval_margin,
            task_type=task_type,
            lexical_overlap=lexical_overlap,
        )
        if self.backend.startswith("sklearn") and self.model is not None:
            proba = self.model.predict_proba([features])[0]
            return round(self._positive_proba(proba, self.model.classes_), 6)
        if not self._coef:
            return 0.5
        logit = self._intercept + sum(c * f for c, f in zip(self._coef, features, strict=False))
        return round(_sigmoid(logit), 6)

    def fingerprint(self) -> str:
        payload = {
            "backend": self.backend,
            "feature_names": self.feature_names,
            "coef": [round(v, 10) for v in self._coef],
            "intercept": round(self._intercept, 10),
            "constant": self._constant_probability,
            "n_samples": self._n_samples,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence_cutoff": self.confidence_cutoff,
            "C": self.C,
            "backend": self.backend,
            "feature_names": list(self.feature_names),
            "coef": list(self._coef),
            "intercept": self._intercept,
            "constant_probability": self._constant_probability,
            "n_samples": self._n_samples,
            "fingerprint": self.fingerprint(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SklearnLogRegRouter:
        router = cls(
            confidence_cutoff=float(data.get("confidence_cutoff", 0.72)),
            C=float(data.get("C", 1.0)),
        )
        router.backend = str(
            data.get("backend") or ("numpy_logreg_restored" if data.get("coef") else "untrained")
        )
        router.model = None
        router._coef = [float(v) for v in data.get("coef", [])]
        router._intercept = float(data.get("intercept", 0.0))
        router._constant_probability = data.get("constant_probability")
        router._n_samples = int(data.get("n_samples", 0))
        router.feature_names = list(data.get("feature_names") or FEATURE_NAMES)
        return router


class HeuristicRouter:
    """Baseline 0.72 confidence-cutoff router wrapper."""

    def __init__(self, confidence_cutoff: float = 0.72, hard_signals: Iterable[str] = ()) -> None:
        self.confidence_cutoff = float(confidence_cutoff)
        self.hard_signals = tuple(hard_signals) or _HARD_SIGNALS

    def should_escalate(self, confidence: float, prompt: str = "") -> bool:
        lower = str(prompt).lower()
        if any(signal in lower for signal in self.hard_signals):
            return True
        return float(confidence) < self.confidence_cutoff

    def predict_easy_probability(
        self,
        prompt: str,
        context: str = "",
        retrieval_margin: float = 0.0,
        task_type: str = "general",
        lexical_overlap: float = 0.0,
    ) -> float:
        lower = f"{prompt} {context}".lower()
        if any(signal in lower for signal in self.hard_signals):
            return 0.0
        return 1.0 if float(retrieval_margin) >= 0.0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence_cutoff": self.confidence_cutoff,
            "hard_signals": list(self.hard_signals),
        }


__all__ = [
    "FEATURE_NAMES",
    "HeuristicRouter",
    "RouterFeatures",
    "SklearnLogRegRouter",
    "extract_features",
]
