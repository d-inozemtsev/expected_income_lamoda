import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error

from src.features import FEATURE_NAMES, build_features, build_target
from src.train import MODEL_PARAMS, train_model
from src.predict import predict_model
from src.validation import validate_baseline, validate_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train', 'predict', 'evaluate', 'validate'])
    parser.add_argument('--task-type', choices=['CPU', 'GPU'], default='CPU')
    parser.add_argument('--rebuild-features', action='store_true')
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent
    data_dir = root_dir / 'data'
    artifacts_dir = root_dir / 'artifacts'
    features_path = data_dir / 'features_selected_69.parquet'

    # Загрузка или генерация признаков
    if features_path.exists() and not args.rebuild_features:
        model_df = pd.read_parquet(features_path)
        print('признаки загружены')
    else:
        orders = pd.read_parquet(data_dir / 'project_orders.parquet')
        products = pd.read_parquet(data_dir / 'products.parquet')
        orders['order_date'] = pd.to_datetime(orders['order_date'])

        model_df = build_features(orders, products)
        model_df.to_parquet(features_path, index=False)

    model_df['order_date'] = pd.to_datetime(model_df['order_date'])

    # Проверка наличия необходимых признаков
    missing_features = set(FEATURE_NAMES) - set(model_df.columns)

    if missing_features:
        raise ValueError(f'Отсутствуют признаки: {missing_features}')

    # Добавление целевой переменной
    if args.mode != 'predict':
        orders = pd.read_parquet(data_dir / 'project_orders.parquet', columns=['order_id', 'shipped'])
        model_df['buy_rate'] = model_df['order_id'].map(build_target(orders))

    test_df = model_df[model_df['order_date'] >= pd.Timestamp('2022-01-15')]

    # Обучение модели
    if args.mode == 'train':
        train_model(model_df, artifacts_dir, task_type=args.task_type)

    # Получение предсказаний
    elif args.mode == 'predict':
        predictions = predict_model(test_df, artifacts_dir)
        predictions.to_csv(artifacts_dir / 'predictions.csv', index=False)
        print('предсказания сохранены')

    # Оценка модели на тестовой выборке
    elif args.mode == 'evaluate':
        model = CatBoostRegressor()
        model.load_model(str(artifacts_dir / 'catboost_selected.cbm'))

        if model.feature_names_ != FEATURE_NAMES:
            raise ValueError('набор признаков модели не совпадает')

        predictions = model.predict(test_df[FEATURE_NAMES])
        y_test = test_df['buy_rate']

        print('признаков:', len(FEATURE_NAMES))
        print('заказов:', len(test_df))
        print('mae, п.п.:', mean_absolute_error(y_test, predictions) * 100)
        print('mae с ограничением, п.п.:', mean_absolute_error(y_test, np.clip(predictions, 0, 1)) * 100)

    # Временная валидация
    elif args.mode == 'validate':
        model = CatBoostRegressor(**MODEL_PARAMS, task_type=args.task_type, verbose=False)

        baseline_results = validate_baseline(model_df)
        model_results = validate_model(model, model_df)

        print(baseline_results)
        print('средняя mae baseline, п.п.:', baseline_results['MAE'].mean() * 100)

        print(model_results)
        print('средняя mae catboost, п.п.:', model_results['MAE'].mean() * 100)


if __name__ == '__main__':
    main()