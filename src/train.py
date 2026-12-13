import pandas as pd

from catboost import CatBoostRegressor
from src.features import FEATURE_NAMES


MODEL_PARAMS = {
    'depth': 12,
    'iterations': 2600,
    'learning_rate': 0.016048401233119448,
    'l2_leaf_reg': 38.796142160589355,
    'bootstrap_type': 'Bayesian',
    'bagging_temperature': 0.8959002604256263,
    'loss_function': 'MAE',
    'random_seed': 42,
    'metric_period': 5,
    'thread_count': 4,
    'allow_writing_files': False
}


def train_model(model_df, artifacts_dir, task_type='CPU'):
    test_start = pd.Timestamp('2022-01-15')
    train_cutoff = test_start - pd.Timedelta(days=14)

    train_mask = model_df['order_date'] <= train_cutoff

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