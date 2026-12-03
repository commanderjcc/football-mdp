"""Pass depth from each route type's typical air yards, averaged and maximized over the routes run on a play."""

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


def typical_route_depths(targets: pd.DataFrame) -> dict[str, float]:
    """Median air yards per BDB route type, from targeted receivers' routes (``routeRan``, ``air_yards``)."""
    known = targets.dropna(subset=["routeRan", "air_yards"])
    return {str(route): float(depth) for route, depth in known.groupby("routeRan").air_yards.median().items()}


def route_depth_scores(routes: Iterable[str], typical: Mapping[str, float]) -> tuple[float, float]:
    """Mean and max typical depth over the routes run, ignoring route types without a typical depth.

    Both are NaN when no run route has a typical depth.
    """
    depths = [typical[route] for route in routes if route in typical]
    if not depths:
        return np.nan, np.nan
    return float(np.mean(depths)), float(np.max(depths))
