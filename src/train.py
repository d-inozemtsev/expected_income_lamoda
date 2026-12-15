import pandas as pd

from catboost import CatBoostRegressor
from src.features import FEATURE_NAMES


MODEL_PARAMS = {
    'depth': 10,
    'iterations': 2000,
    'learning_rate': 0.01944051876,
    'l2_leaf_reg': 13.30858007,
    'loss_function': 'MAE',
    'random_seed': 42,
    'metric_period': 5,
    'allow_writing_files': False
}


def train_model(model_df, artifacts_dir, task_type='CPU'):
    test_start = pd.Timestamp('2022-01-15')
    train_cutoff = test_start - pd.Timedelta(days=14)

    dates = pd.to_datetime(model_df['order_date']).dt.normalize()
    train_mask = dates <= train_cutoff

    X_train = model_df.loc[train_mask, FEATURE_NAMES]
    y_train = model_df.loc[train_mask, 'buy_rate']

    print('заказов в обучении:', len(X_train))
    print('признаков:', len(FEATURE_NAMES))
    print('обучение модели')

    model = CatBoostRegressor(**MODEL_PARAMS, task_type=task_type, verbose=200)
    model.fit(X_train, y_train)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(artifacts_dir / 'catboost_selected.cbm'))

    print('модель сохранена')

    return model