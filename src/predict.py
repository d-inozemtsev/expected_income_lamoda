import json
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from src.features import build_features


def predict_model(model_df, artifacts_dir):
    model = CatBoostRegressor()
    model.load_model(str(artifacts_dir / 'model.cbm'))

    with open(artifacts_dir / 'model_info.json', encoding='utf-8') as file:
        model_info = json.load(file)

    feature_names = model_info['features']
    predictions = model.predict(model_df[feature_names])
    predictions = np.clip(predictions, 0, 1)

    result = model_df[['order_id']].copy()
    result['predicted_buy_rate'] = predictions

    return result


def predict_orders(new_orders, history, products, artifacts_dir):
    new_orders = new_orders.copy()
    new_orders['shipped'] = np.nan

    orders = pd.concat([history, new_orders], ignore_index=True)
    orders['order_date'] = pd.to_datetime(orders['order_date'])

    model_df = build_features(orders, products)
    model_df = model_df[model_df['order_id'].isin(new_orders['order_id'])]

    return predict_model(model_df, artifacts_dir)