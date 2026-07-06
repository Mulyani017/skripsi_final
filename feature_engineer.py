import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class SingleModelFeatureEngineer(BaseEstimator, TransformerMixin):
    """Feature engineering untuk single hypertension risk model."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()

        # BP-derived features
        X['pulse_pressure'] = X['tekanan_darah_sistolik'] - X['tekanan_darah_diastolik']
        X['mean_arterial_pressure'] = (X['tekanan_darah_sistolik'] + 2 * X['tekanan_darah_diastolik']) / 3

        # Categories
        X['bmi_category'] = pd.cut(
            X['indeks_masa_tubuh'],
            bins=[0, 18.5, 25, 30, 100],
            labels=['underweight', 'normal', 'overweight', 'obese']
        ).astype(str)

        X['age_group'] = pd.cut(
            X['usia'],
            bins=[0, 40, 60, 100],
            labels=['young', 'middle', 'elderly']
        ).astype(str)

        # Interactions between BP and risk factors
        X['sistolik_x_usia'] = X['tekanan_darah_sistolik'] * X['usia']
        X['sistolik_x_bmi'] = X['tekanan_darah_sistolik'] * X['indeks_masa_tubuh']
        X['sistolik_x_merokok'] = X['tekanan_darah_sistolik'] * X['kebiasaan_merokok']
        X['diastolik_x_usia'] = X['tekanan_darah_diastolik'] * X['usia']
        X['diastolik_x_bmi'] = X['tekanan_darah_diastolik'] * X['indeks_masa_tubuh']

        return X
