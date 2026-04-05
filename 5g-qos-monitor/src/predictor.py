"""
predictor.py
------------
Predictive module that forecasts QoS violations by analysing
historical link-utilization trends.

Approach
~~~~~~~~
* Short-term  : Exponentially-weighted moving average (EWMA) for
                next-tick utilization.
* Medium-term : Linear regression over the last N samples to estimate
                a trend slope.
* Alert logic : Combine the point forecast with the trend slope to
                predict whether utilization will breach a threshold
                within a configurable horizon (default 10 ticks).
"""

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from network_graph import NetworkGraph


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class PredictionResult:
    src: str
    dst: str
    current_utilization: float
    predicted_utilization: float    # forecast at `horizon` ticks ahead
    trend_slope: float              # utilization change per tick
    horizon_ticks: int
    breach_probability: float       # 0.0 – 1.0
    alert_level: str                # none | warning | critical
    timestamp: float = field(default_factory=time.time)

    @property
    def link_id(self) -> str:
        return f"{min(self.src, self.dst)}↔{max(self.src, self.dst)}"


# ─────────────────────────────────────────────
# Predictor
# ─────────────────────────────────────────────

class QoSPredictor:
    """
    Lightweight, zero-dependency predictor suitable for real-time use
    inside an event-driven network management loop.
    """

    WARN_THRESHOLD     = 0.75   # predicted utilization → warning alert
    CRITICAL_THRESHOLD = 0.90   # predicted utilization → critical alert

    def __init__(
        self,
        graph: NetworkGraph,
        ewma_alpha: float = 0.3,
        horizon: int = 10,
        min_samples: int = 5,
    ):
        """
        Parameters
        ----------
        graph       : live NetworkGraph instance
        ewma_alpha  : smoothing factor  (0 < α ≤ 1; higher = more reactive)
        horizon     : ticks ahead to forecast
        min_samples : minimum history length before predictions are issued
        """
        self._graph      = graph
        self._alpha      = ewma_alpha
        self._horizon    = horizon
        self._min_samples = min_samples

        # Per-link EWMA state
        self._ewma: Dict[Tuple[str, str], float] = {}

    # ── Internal helpers ─────────────────────

    @staticmethod
    def _linear_regression(y: List[float]) -> Tuple[float, float]:
        """Return (slope, intercept) of a simple OLS regression over y."""
        n = len(y)
        if n < 2:
            return 0.0, (y[0] if y else 0.0)
        x_mean = (n - 1) / 2.0
        y_mean = sum(y) / n
        ss_xx  = sum((i - x_mean) ** 2 for i in range(n))
        ss_xy  = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(y))
        slope  = ss_xy / ss_xx if ss_xx else 0.0
        intercept = y_mean - slope * x_mean
        return slope, intercept

    def _update_ewma(self, key: Tuple[str, str], value: float) -> float:
        prev = self._ewma.get(key, value)
        new  = self._alpha * value + (1.0 - self._alpha) * prev
        self._ewma[key] = new
        return new

    @staticmethod
    def _breach_probability(predicted: float, threshold: float, std: float = 0.05) -> float:
        """
        Gaussian CDF approximation of P(actual > threshold) given the
        predicted mean and an assumed standard deviation.
        """
        if std <= 0:
            return 1.0 if predicted >= threshold else 0.0
        z = (predicted - threshold) / std
        # Rational approximation of the normal CDF
        t = 1.0 / (1.0 + 0.2316419 * abs(z))
        poly = t * (0.319381530
                    + t * (-0.356563782
                    + t * (1.781477937
                    + t * (-1.821255978
                    + t *  1.330274429))))
        cdf = 1.0 - (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * z * z) * poly
        return cdf if z >= 0 else 1.0 - cdf

    # ── Public API ───────────────────────────

    def predict_link(self, src: str, dst: str) -> Optional[PredictionResult]:
        """
        Produce a prediction for a single link.
        Returns None if insufficient history is available.
        """
        history = self._graph.utilization_history(src, dst)
        current = self._graph.get_edge(src, dst)
        if current is None:
            return None

        key = (min(src, dst), max(src, dst))
        ewma_val = self._update_ewma(key, current.utilization)

        if len(history) < self._min_samples:
            return None

        slope, intercept = self._linear_regression(history[-20:])   # last 20 samples
        last_idx         = len(history[-20:]) - 1
        predicted        = intercept + slope * (last_idx + self._horizon)
        # Blend regression forecast with EWMA for stability
        predicted = 0.6 * predicted + 0.4 * (ewma_val + slope * self._horizon)
        predicted = max(0.0, min(1.0, predicted))

        # Estimate residual std from history
        fitted = [intercept + slope * i for i in range(len(history[-20:]))]
        resids = [a - b for a, b in zip(history[-20:], fitted)]
        std    = (sum(r ** 2 for r in resids) / max(len(resids) - 1, 1)) ** 0.5

        breach_prob = self._breach_probability(predicted, self.WARN_THRESHOLD, std)

        if predicted >= self.CRITICAL_THRESHOLD:
            alert = "critical"
        elif predicted >= self.WARN_THRESHOLD:
            alert = "warning"
        else:
            alert = "none"

        return PredictionResult(
            src                  = src,
            dst                  = dst,
            current_utilization  = current.utilization,
            predicted_utilization= predicted,
            trend_slope          = slope,
            horizon_ticks        = self._horizon,
            breach_probability   = breach_prob,
            alert_level          = alert,
        )

    def predict_all(self) -> List[PredictionResult]:
        """Run predictions over every link in the graph."""
        results = []
        for s, d, _ in self._graph.edges:
            r = self.predict_link(s, d)
            if r is not None:
                results.append(r)
        # Sort: critical first, then by breach probability descending
        results.sort(key=lambda r: (-{"critical": 2, "warning": 1, "none": 0}[r.alert_level],
                                    -r.breach_probability))
        return results

    def top_alerts(self, n: int = 5) -> List[PredictionResult]:
        return [r for r in self.predict_all() if r.alert_level != "none"][:n]
