"""Classical pointwise baselines for missing-sensor reconstruction."""

from typing import Any

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_baselines(
    config: dict[str, Any],
    random_seed: int,
    tuned_ridge_alpha: float | None = None,
) -> dict[str, Any]:
    """Create the configured mean, Ridge, and Random Forest regressors."""
    forest = config["random_forest"]
    models = {
        "mean": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=float(config["ridge_alpha"])),
        "random_forest": RandomForestRegressor(
            n_estimators=int(forest["n_estimators"]),
            max_depth=forest["max_depth"],
            min_samples_leaf=int(forest["min_samples_leaf"]),
            max_features=forest["max_features"],
            n_jobs=int(forest["n_jobs"]),
            random_state=random_seed,
        ),
    }
    if tuned_ridge_alpha is not None:
        models["ridge_scaled_cv"] = build_scaled_ridge(tuned_ridge_alpha)
    return models


def build_scaled_ridge(alpha: float) -> Any:
    """Create an input-standardized Ridge regressor."""
    return make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
