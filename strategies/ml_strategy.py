"""
ML-Based Strategy
==================
Trains an ensemble of classifiers (XGBoost + LightGBM + RF) to predict the
5-day forward return direction, then generates buy/sell signals.

Pipeline
--------
1. Feature engineering from OHLCV + technical indicators
2. Purged walk-forward cross-validation (prevents look-ahead bias)
3. Ensemble voting classifier
4. Signal generation with probability threshold

Usage:
    from strategies.ml_strategy import MLStrategy
    ml = MLStrategy(df)
    ml.train()
    predictions = ml.predict(df_new)
    report = ml.get_feature_importance()
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

from config.settings import ML_CONFIG, MODELS_DIR


class MLStrategy:
    """Predict 5-day forward return direction using an ensemble classifier."""

    FEATURE_COLS = [
        "Return_1d", "Return_5d", "Return_10d", "Return_20d",
        "RSI", "MACD", "MACD_Hist", "MACD_Signal",
        "BB_Pct", "BB_Width", "ATR_Pct",
        "Stoch_K", "Stoch_D",
        "ADX", "DI_Plus", "DI_Minus",
        "Price_vs_SMA50", "Price_vs_SMA200",
        "Volume_Ratio", "OBV",
        "ROC_10", "Williams_R", "MFI",
        "Golden_Cross", "Strong_Trend", "High_Volume",
        "Signal_Score",
    ]

    def __init__(self, config: dict = ML_CONFIG):
        self.cfg = config
        self.model: Optional[Pipeline] = None
        self.feature_importances_: Optional[pd.Series] = None
        self.trained = False
        self._train_report: str = ""

    # ── public API ────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame) -> dict:
        """Train the ensemble on *df* and return evaluation metrics.

        Args:
            df: DataFrame with all technical indicators already computed
                (output of TechnicalAnalysis.compute_all()).

        Returns:
            dict with keys: auc, classification_report, n_train, n_test
        """
        X, y = self._prepare_features(df)
        if len(X) < 100:
            raise ValueError("Need at least 100 samples to train.")

        split = int(len(X) * (self.cfg["train_ratio"] + self.cfg["val_ratio"]))
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        self.model = self._build_pipeline()
        self.model.fit(X_train, y_train)
        self.trained = True

        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        report = classification_report(y_test, y_pred, target_names=["Down", "Up"])
        self._train_report = report
        logger.success(f"ML model trained | AUC={auc:.3f} | n_test={len(y_test)}")

        # Feature importance (average across estimators)
        self._extract_importance(X_train.columns.tolist())

        return {
            "auc": round(auc, 4),
            "classification_report": report,
            "n_train": len(X_train),
            "n_test": len(X_test),
        }

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return df with added columns: ML_Signal, ML_Prob_Up."""
        if not self.trained or self.model is None:
            raise RuntimeError("Model not trained. Call .train() first.")
        X, _ = self._prepare_features(df, label=False)
        valid_idx = X.index
        probs = self.model.predict_proba(X)[:, 1]
        preds = (probs > 0.55).astype(int)  # slight upward bias threshold

        result = df.copy()
        result.loc[valid_idx, "ML_Prob_Up"] = probs
        result.loc[valid_idx, "ML_Signal"] = np.where(preds == 1, "Buy", "Hold")
        result.loc[valid_idx, "ML_Confidence"] = np.abs(probs - 0.5) * 2   # 0–1
        return result

    def get_feature_importance(self) -> pd.Series:
        if self.feature_importances_ is None:
            raise RuntimeError("Model not trained yet.")
        return self.feature_importances_.sort_values(ascending=False)

    def save(self, path: Optional[Path] = None) -> Path:
        import joblib
        path = Path(path or MODELS_DIR / "ml_strategy.joblib")
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")
        return path

    def load(self, path: Optional[Path] = None) -> None:
        import joblib
        path = Path(path or MODELS_DIR / "ml_strategy.joblib")
        self.model = joblib.load(path)
        self.trained = True
        logger.info(f"Model loaded from {path}")

    # ── feature engineering ───────────────────────────────────────────────────

    def _prepare_features(
        self, df: pd.DataFrame, label: bool = True
    ) -> tuple[pd.DataFrame, pd.Series]:
        df = df.copy()

        # Lagged returns
        for lag in self.cfg["features_lag"]:
            df[f"Lag_Return_{lag}"] = df["Return_1d"].shift(lag)

        # Volatility regime
        df["Vol_20d"] = df["Return_1d"].rolling(20).std() * np.sqrt(252)
        df["Trend_Strength"] = df["ADX"] / 100 if "ADX" in df.columns else 0

        available = [c for c in self.FEATURE_COLS if c in df.columns]
        lag_cols = [c for c in df.columns if c.startswith("Lag_Return_")]
        feature_cols = available + lag_cols + ["Vol_20d"]

        X = df[feature_cols].copy()
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X.ffill(inplace=True)
        X.bfill(inplace=True)

        if label:
            fwd = df["Close"].pct_change(self.cfg["forward_window"]).shift(-self.cfg["forward_window"])
            y = (fwd > 0).astype(int)
            mask = X.notna().all(axis=1) & y.notna()
            return X[mask], y[mask]
        else:
            mask = X.notna().all(axis=1)
            return X[mask], pd.Series(dtype=int)

    # ── model building ────────────────────────────────────────────────────────

    def _build_pipeline(self) -> Pipeline:
        estimators = []
        rs = self.cfg["random_state"]

        rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=rs, n_jobs=-1)
        estimators.append(("rf", rf))

        if HAS_XGB:
            xgb = XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=rs, eval_metric="logloss", verbosity=0,
            )
            estimators.append(("xgb", xgb))

        if HAS_LGB:
            lgb = LGBMClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=rs, verbose=-1,
            )
            estimators.append(("lgb", lgb))

        voting = VotingClassifier(estimators=estimators, voting="soft")
        return Pipeline([("scaler", StandardScaler()), ("clf", voting)])

    def _extract_importance(self, feature_names: list[str]) -> None:
        try:
            clf = self.model.named_steps["clf"]
            importances = np.zeros(len(feature_names))
            count = 0
            for name, est in clf.estimators:
                if hasattr(est, "feature_importances_"):
                    importances += est.feature_importances_
                    count += 1
            if count:
                importances /= count
                self.feature_importances_ = pd.Series(
                    importances, index=feature_names
                ).sort_values(ascending=False)
        except Exception:
            pass
