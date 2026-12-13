import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from src.features import FEATURE_NAMES


def temporal_folds(data):
    dates = pd.to_datetime(data['order_date']).dt.normalize()
    val_months = pd.date_range('2021-09-01', '2021-12-01', freq='MS')

    for start in val_months:
        end = start + pd.DateOffset(months=1)
        cutoff = start - pd.Timedelta(days=14)

        train_idx = np.flatnonzero(dates <= cutoff)
        val_idx = np.flatnonzero((dates >= start) & (dates < end))

        yield start, train_idx, val_idx


def validate_baseline(data):
    results = []
    y = data['buy_rate'].to_numpy()

    for start, train_idx, val_idx in temporal_folds(data):
        median_buy_rate = np.median(y[train_idx])
        predictions = np.full(len(val_idx), median_buy_rate)
        mae = mean_absolute_error(y[val_idx], predictions)

        results.append({
            'Месяц': start.strftime('%Y-%m'),
            'Заказов в обучении': len(train_idx),
            'Заказов в валидации': len(val_idx),
            'Прогноз baseline': median_buy_rate,
            'MAE': mae,
            'MAE, п.п.': mae * 100
        })

    return pd.DataFrame(results).set_index('Месяц')


def validate_model(model, data, features=FEATURE_NAMES):
    results = []
    X = data[features].astype('float32')
    y = data['buy_rate'].to_numpy()

    for start, train_idx, val_idx in temporal_folds(data):
        print(f'{start:%Y-%m}: обучение', flush=True)

        fold_model = clone(model)
        fold_model.fit(X.iloc[train_idx], y[train_idx])

        predictions = fold_model.predict(X.iloc[val_idx])
        mae = mean_absolute_error(y[val_idx], predictions)

        results.append({
            'Месяц': start.strftime('%Y-%m'),
            'Заказов в обучении': len(train_idx),
            'Заказов в валидации': len(val_idx),
            'MAE': mae,
            'MAE, п.п.': mae * 100
        })

        print(f'{start:%Y-%m}: mae = {mae:.6f}', flush=True)

    return pd.DataFrame(results).set_index('Месяц')