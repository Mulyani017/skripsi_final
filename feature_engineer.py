import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Tambahkan fitur turunan dari fitur dasar risiko hipertensi."""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        bins = [0, 18.5, 25, 30, 100]
        labels = ['underweight', 'normal', 'overweight', 'obese']
        X['bmi_category'] = pd.cut(X['indeks_masa_tubuh'], bins=bins, labels=labels)

        age_bins = [0, 40, 60, 100]
        age_labels = ['young', 'middle', 'elderly']
        X['age_group'] = pd.cut(X['usia'], bins=age_bins, labels=age_labels)

        X['usia_x_bmi'] = X['usia'] * X['indeks_masa_tubuh']
        X['usia_x_merokok'] = X['usia'] * X['kebiasaan_merokok']
        X['bmi_x_merokok'] = X['indeks_masa_tubuh'] * X['kebiasaan_merokok']

        return X
