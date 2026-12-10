"""Shared utilities for train_model.py and main.py.

IQRClipper lives in a dedicated module so joblib can unpickle saved artefacts
from any process regardless of the entrypoint module name.
"""


class IQRClipper:
    """
    Caps numeric column values to [Q1 - 1.5*IQR, Q3 + 1.5*IQR].

    Fit on training data only; then transform val/test/inference data
    to prevent data leakage.
    """

    def __init__(self, cols: list[str]):
        self.cols    = cols
        self.bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, df):
        import pandas as pd
        for col in self.cols:
            q1  = df[col].quantile(0.25)
            q3  = df[col].quantile(0.75)
            iqr = q3 - q1
            self.bounds_[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return self

    def transform(self, df):
        df = df.copy()
        for col in self.cols:
            lo, hi = self.bounds_[col]
            df[col] = df[col].clip(lower=lo, upper=hi)
        return df

    def fit_transform(self, df):
        return self.fit(df).transform(df)
