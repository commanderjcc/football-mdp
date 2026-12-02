"""P(long pass) from a logistic regression on the charted route set and formation, fit on throws."""

from collections import Counter
from collections.abc import Iterable

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline


def play_features(routes: Iterable[str], formation: str | None, alignment: str | None) -> dict[str, float]:
    """Route counts plus one-hot offensive formation and receiver alignment. Missing charting adds no feature."""
    features: dict[str, float] = {f"route={route}": float(n) for route, n in Counter(routes).items()}
    if isinstance(formation, str):
        features[f"formation={formation}"] = 1.0
    if isinstance(alignment, str):
        features[f"alignment={alignment}"] = 1.0
    return features


def fit_long_classifier(features: list[dict[str, float]], long: Iterable[bool]) -> Pipeline:
    model = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=2000))
    return model.fit(features, list(long))


def long_probability(model: Pipeline, features: list[dict[str, float]]) -> list[float]:
    return model.predict_proba(features)[:, list(model.classes_).index(True)].tolist()
