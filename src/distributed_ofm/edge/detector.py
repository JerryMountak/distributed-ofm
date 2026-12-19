from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestClassifier

EPS = 1e-6
MAD_SCALE = 1.4826
MIN_CALIBRATION_SCORES = 30


@dataclass
class DetectorOutput:
    tick: int
    suspicion: dict[str, float]  # detector-specific suspicion score per service
    smoothed: dict[str, float]  # EWMA of suspicion (what alarms use)
    firing: set[str] = field(default_factory=set)  # services currently in alarm
    fired_now: set[str] = field(default_factory=set)  # services whose alarm rose this tick


@dataclass(frozen=True)
class FeatureConfig:
    mode: str = "rolling+global"  # "global" | "rolling" | "rolling+global"
    rolling_n: int = 10
    warmup: int = 3  # previous windows required before the rolling baseline replaces the global one
    floor_frac: float = 0.1  # rolling scale floor as a fraction of the global scale

    def __post_init__(self) -> None:
        if self.mode not in {"global", "rolling", "rolling+global"}:
            raise ValueError(f"unknown feature mode {self.mode!r}")
        if self.rolling_n < 1 or not 1 <= self.warmup <= self.rolling_n:
            raise ValueError("require rolling_n >= 1 and 1 <= warmup <= rolling_n")


@dataclass(frozen=True)
class AlarmConfig:
    hi_percentile: float = 95.0
    lo_percentile: float = 80.0
    k: int = 1
    n: int = 1
    alpha: float = 1.0
    # Held-out normal scores are mostly exactly zero, so percentiles alone can
    # degenerate to 0; thresholds never go below these floors (score units).
    hi_floor: float = 0.5
    lo_floor: float = 0.25

    def __post_init__(self) -> None:
        if not 0 < self.lo_percentile < self.hi_percentile <= 100:
            raise ValueError("require 0 < lo_percentile < hi_percentile <= 100")
        if not 1 <= self.k <= self.n:
            raise ValueError("require 1 <= k <= n")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not 0 <= self.lo_floor < self.hi_floor:
            raise ValueError("require 0 <= lo_floor < hi_floor")


@dataclass
class ServiceSequence:
    """Chronological windows of one service in one episode."""

    service: str
    windows: np.ndarray  # [N, T, M]
    labels: np.ndarray  # [N] in {0, 1}
    keep: np.ndarray | None = None  # [N] bool; False windows stay in the stream but not in training


def ewma(scores: np.ndarray, alpha: float) -> np.ndarray:
    if alpha == 1.0:
        return np.asarray(scores, dtype=np.float64)
    
    out = np.empty(len(scores), dtype=np.float64)
    previous = 0.0
    
    for index, score in enumerate(scores):
        previous = alpha * score + (1 - alpha) * previous
        out[index] = previous
    
    return out


def calibrate_thresholds(
    streams: list[tuple[str, np.ndarray, np.ndarray]], config: AlarmConfig
) -> dict[str, tuple[float, float]]:
    """streams: (service, raw held-out scores [N], normal mask [N]) per episode.

    Thresholds are percentiles of the smoothed held-out normal scores of each
    service (never below the config floors); services with too few normal
    scores fall back to the pooled value.
    """
    pooled: dict[str, list[np.ndarray]] = {}
    for service, scores, normal in streams:
        pooled.setdefault(service, []).append(ewma(scores, config.alpha)[normal])
    
    values = {service: np.concatenate(parts) for service, parts in pooled.items()}
    everything = np.concatenate(list(values.values()))
    if not len(everything):
        raise ValueError("no normal scores to calibrate thresholds")

    def pair(sample: np.ndarray) -> tuple[float, float]:
        hi = max(float(np.percentile(sample, config.hi_percentile)), config.hi_floor)
        lo = min(max(float(np.percentile(sample, config.lo_percentile)), config.lo_floor), hi)
        return hi, lo

    fallback = pair(everything)
    
    return {
        service: pair(sample) if len(sample) >= MIN_CALIBRATION_SCORES else fallback
        for service, sample in values.items()
    }


class AlarmLayer:
    """EWMA smoothing, then raise on k of the last n ticks above the service's
    high threshold and clear when the score drops below its low threshold."""

    def __init__(
        self,
        config: AlarmConfig | None = None,
        thresholds: dict[str, tuple[float, float]] | None = None,
    ):
        self.config = config or AlarmConfig()
        self.thresholds = dict(thresholds or {})
        self.reset()

    def reset(self) -> None:
        self._ewma: dict[str, float] = {}
        self._firing: set[str] = set()
        self._states: dict[str, _Persistence] = {}

    def configure(
        self, config: AlarmConfig, thresholds: dict[str, tuple[float, float]]
    ) -> None:
        self.config = config
        self.thresholds = dict(thresholds)
        self.reset()

    def step(self, tick: int, suspicion: dict[str, float]) -> DetectorOutput:
        if not self.thresholds:
            raise RuntimeError("alarm thresholds are not calibrated")
        
        smoothed: dict[str, float] = {}
        fired_now: set[str] = set()
        for service, score in suspicion.items():
            value = self.config.alpha * score + (1 - self.config.alpha) * self._ewma.get(service, 0.0)
            self._ewma[service] = smoothed[service] = float(value)
            state = self._states.setdefault(service, _Persistence(self.config))
            firing, rose = state.update(value, *self.thresholds[service])
            
            if firing:
                self._firing.add(service)
            else:
                self._firing.discard(service)
            
            if rose:
                fired_now.add(service)
        
        return DetectorOutput(tick, dict(suspicion), smoothed, set(self._firing), fired_now)


class _Persistence:
    def __init__(self, config: AlarmConfig):
        self.config = config
        self.hits: deque[bool] = deque(maxlen=config.n)
        self.firing = False

    def update(self, value: float, hi: float, lo: float) -> tuple[bool, bool]:
        """Returns (firing, rose) after observing one smoothed score."""
        self.hits.append(value > hi)
        if self.firing:
            if value < lo:
                self.firing = False
                self.hits.clear()
            
            return self.firing, False
        
        if sum(self.hits) >= self.config.k:
            self.firing = True
            return True, True
        
        return False, False


def alarm_sequence(
    scores: np.ndarray, thresholds: tuple[float, float], config: AlarmConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Replay the alarm layer on one service's raw score sequence.
    Returns (firing, rose) boolean arrays."""
    state = _Persistence(config)
    firing = np.zeros(len(scores), bool)
    rose = np.zeros(len(scores), bool)
    
    for index, value in enumerate(ewma(scores, config.alpha)):
        firing[index], rose[index] = state.update(value, *thresholds)
    
    return firing, rose


def _window_features_batch(windows: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Vectorized equivalent of window_features for [N, T, M] arrays."""
    z = (windows - mu) / sd
    centered_ticks = np.arange(windows.shape[1], dtype=np.float64)
    centered_ticks -= centered_ticks.mean()
    slope = np.einsum("ntm,t->nm", z, centered_ticks) / np.dot(centered_ticks, centered_ticks)
    
    return np.concatenate(
        [z.mean(axis=1), z.std(axis=1), np.abs(z).max(axis=1), slope],
        axis=1,
    )


def _history_stats(means: np.ndarray, stds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median/MAD baseline over the last axis (history) of window means and stds."""
    centre = np.nanmedian(means, axis=-1)
    spread = MAD_SCALE * np.nanmedian(np.abs(means - centre[..., None]), axis=-1)
    within = np.nanmedian(stds, axis=-1)
    return centre, np.sqrt(within**2 + spread**2)


def rolling_history_batch(
    means: np.ndarray, stds: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rolling baseline for every window of one chronological [N, M] sequence,
    using only the previous n windows. Returns centre, scale and history length."""
    count = len(means)
    pad = np.full((n, means.shape[1]), np.nan)
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        centre, scale = _history_stats(
            sliding_window_view(np.vstack([pad, means]), n, axis=0)[:count],
            sliding_window_view(np.vstack([pad, stds]), n, axis=0)[:count],
        )
    
    return centre, scale, np.minimum(np.arange(count), n)


def build_features(
    windows: np.ndarray,
    history: tuple[np.ndarray, np.ndarray, np.ndarray],
    previous: tuple[np.ndarray, np.ndarray],
    baseline: tuple[np.ndarray, np.ndarray],
    config: FeatureConfig,
) -> np.ndarray:
    """Feature matrix for [N, T, M] windows given each window's rolling history
    (centre, scale, length) and the preceding window's (mean, std) [N, M].

    Shared by training (whole sequences) and streaming inference (one window)
    so both paths compute identical features.
    """
    g_mu, g_sd = baseline
    parts: list[np.ndarray] = []
    if config.mode in {"global", "rolling+global"}:
        parts.append(_window_features_batch(windows, g_mu, g_sd))
    if config.mode != "global":
        centre, scale, length = history
        warm = (length >= config.warmup)[:, None]
        mu = np.where(warm, centre, g_mu)
        sd = np.where(warm, np.maximum(scale, config.floor_frac * g_sd), g_sd)
        sd = np.maximum(sd, EPS)
        parts.append(_window_features_batch(windows, mu[:, None, :], sd[:, None, :]))
        means, stds = windows.mean(axis=1), windows.std(axis=1)
        parts.append((means - previous[0]) / sd)
        parts.append((stds - previous[1]) / sd)
    return np.concatenate(parts, axis=1)


def sequence_features(
    windows: np.ndarray, baseline: tuple[np.ndarray, np.ndarray], config: FeatureConfig
) -> np.ndarray:
    windows = windows.astype(np.float64)
    means, stds = windows.mean(axis=1), windows.std(axis=1)
    previous = (np.vstack([means[:1], means[:-1]]), np.vstack([stds[:1], stds[:-1]]))
    history = rolling_history_batch(means, stds, config.rolling_n)
    return build_features(windows, history, previous, baseline, config)


class _ServiceState:
    """Streaming rolling-baseline state for one service."""

    def __init__(self, n: int):
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=n)
        self.previous: tuple[np.ndarray, np.ndarray] | None = None

    def features(
        self, window: np.ndarray, baseline: tuple[np.ndarray, np.ndarray], config: FeatureConfig
    ) -> np.ndarray:
        window = window.astype(np.float64)[None]
        mean, std = window.mean(axis=1), window.std(axis=1)
        if self.history:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                centre, scale = _history_stats(
                    np.stack([m[0] for m, _ in self.history], axis=-1)[None],
                    np.stack([s[0] for _, s in self.history], axis=-1)[None],
                )
        else:
            centre = scale = np.full_like(mean, np.nan)
        previous = self.previous or (mean, std)
        row = build_features(
            window, (centre, scale, np.array([len(self.history)])), previous, baseline, config
        )
        self.history.append((mean, std))
        self.previous = (mean, std)
        return row[0]


class MetricDetector:
    """Shared forest over per-service features with a calibrated alarm layer.

    ``step`` is stateful (rolling baselines and alarm state): call it once per
    tick, in order, and ``reset`` between episodes.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int = 8,
        seed: int = 42,
        features: FeatureConfig | None = None,
        alarm_config: AlarmConfig | None = None,
    ):
        self.features = features or FeatureConfig()
        self.rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=1,
            random_state=seed,
        )
        self.baseline: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.alarm_layer = AlarmLayer(alarm_config)
        self.reset()

    def reset(self) -> None:
        self.alarm_layer.reset()
        self._state: dict[str, _ServiceState] = {}

    def configure_alarm(
        self, config: AlarmConfig, thresholds: dict[str, tuple[float, float]]
    ) -> None:
        self.alarm_layer.configure(config, thresholds)

    # --- training ---
    def fit(self, sequences: list[ServiceSequence]) -> MetricDetector:
        """Per-service global baseline from kept label-0 windows; forest on kept windows."""
        pooled: dict[str, list[np.ndarray]] = {}
        for seq in sequences:
            if seq.labels.shape != (len(seq.windows),):
                raise ValueError(f"labels for {seq.service!r} must have shape ({len(seq.windows)},)")
            keep = np.ones(len(seq.windows), bool) if seq.keep is None else seq.keep
            normal = seq.windows[keep & (seq.labels == 0)]
            if len(normal):
                pooled.setdefault(seq.service, []).append(normal.reshape(-1, normal.shape[-1]))
        self.baseline = {}
        for service, parts in pooled.items():
            flat = np.concatenate(parts).astype(np.float64)
            self.baseline[service] = (flat.mean(0), np.maximum(flat.std(0), EPS))
        X, y = [], []
        for seq in sequences:
            if seq.service not in self.baseline:
                raise ValueError(f"service {seq.service!r} has no label-0 windows for baseline fitting")
            keep = np.ones(len(seq.windows), bool) if seq.keep is None else seq.keep
            features = sequence_features(seq.windows, self.baseline[seq.service], self.features)
            X.append(features[keep])
            y.append(seq.labels[keep])
        X_array, y_array = np.concatenate(X), np.concatenate(y)
        if len(np.unique(y_array)) != 2:
            raise ValueError("classifier fitting requires samples from both classes")
        self.rf.fit(X_array, y_array)
        return self

    def score_sequence(self, seq: ServiceSequence) -> np.ndarray:
        """Raw forest probabilities for every window of a chronological sequence."""
        features = sequence_features(seq.windows, self.baseline[seq.service], self.features)
        return self.rf.predict_proba(features)[:, 1]

    # --- inference ---
    def predict_suspicion(self, windows: dict[str, np.ndarray]) -> dict[str, float]:
        """Raw forest probabilities for the latest [T, M] window per service.

        Advances each service's rolling baseline, so call once per tick.
        """
        svcs = list(windows)
        X = np.stack(
            [
                self._state.setdefault(s, _ServiceState(self.features.rolling_n)).features(
                    windows[s], self.baseline[s], self.features
                )
                for s in svcs
            ]
        )
        p = self.rf.predict_proba(X)[:, 1]
        return {service: float(score) for service, score in zip(svcs, p, strict=True)}

    def step(self, tick: int, windows: dict[str, np.ndarray]) -> DetectorOutput:
        """windows[svc]: [T, M] latest raw metric window for each local service."""
        return self.alarm_layer.step(tick, self.predict_suspicion(windows))
