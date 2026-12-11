import json
import pandas as pd

from catboost import CatBoostRegressor

MODEL_PARAMS = {
    'depth': 10,
    'iterations': 2200,
    'learning_rate': 0.021958258396180416,
    'l2_leaf_reg': 18.488368211037592,
    'loss_function': 'MAE',
    'random_seed': 42,
    'thread_count': 4,
    'allow_writing_files': False
}


def train_model(model_df, artifacts_dir, task_type='CPU'):
    test_start = pd.Timestamp('2022-01-15')
    train_cutoff = test_start - pd.Timedelta(days=14)

    feature_names = [col for col in model_df.columns if col not in ['order_id', 'customer_id', 'order_date', 'buy_rate']]
    train_mask = model_df['order_date'] <= train_cutoff

    X_train = model_df.loc[train_mask, feature_names]
    y_train = model_df.loc[train_mask, 'buy_rate']

    print('заказов в обучении:', len(X_train))
    print('признаков:', len(feature_names))
    print('обучение модели')

    model = CatBoostRegressor(**MODEL_PARAMS, task_type=task_type, verbose=200)
    model.fit(X_train, y_train)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(artifacts_dir / 'model.cbm'))

    model_info = {
        'target': 'buy_rate',
        'features': feature_names,
        'parameters': model.get_params(),
        'train_cutoff': str(train_cutoff.date()),
        'n_train_orders': len(y_train)
    }

    with open(artifacts_dir / 'model_info.json', 'w', encoding='utf-8') as file:
        json.dump(model_info, file, ensure_ascii=False, indent=2)

    print('модель сохранена')

    return model