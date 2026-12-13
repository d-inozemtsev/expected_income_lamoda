import argparse
from pathlib import Path
import pandas as pd

from src.features import build_features, build_target
from src.train import train_model
from src.predict import predict_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train', 'predict'])
    parser.add_argument('--task-type', choices=['CPU', 'GPU'], default='CPU')
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent
    data_dir = root_dir / 'data'
    artifacts_dir = root_dir / 'artifacts'

    features_path = data_dir / 'features_selected.parquet'

    if features_path.exists():
        model_df = pd.read_parquet(features_path)
        print('признаки загружены')
    else:
        orders = pd.read_parquet(data_dir / 'project_orders.parquet')
        products = pd.read_parquet(data_dir / 'products.parquet')
        orders['order_date'] = pd.to_datetime(orders['order_date'])

        model_df = build_features(orders, products)
        model_df.to_parquet(features_path, index=False)

    if args.mode == 'train':
        orders = pd.read_parquet(data_dir / 'project_orders.parquet', columns=['order_id', 'shipped'])
        model_df['buy_rate'] = model_df['order_id'].map(build_target(orders))
        train_model(model_df, artifacts_dir, task_type=args.task_type)

    elif args.mode == 'predict':
        test_df = model_df[model_df['order_date'] >= pd.Timestamp('2022-01-15')]
        predictions = predict_model(test_df, artifacts_dir)
        predictions.to_csv(artifacts_dir / 'predictions.csv', index=False)
        print('предсказания сохранены')


if __name__ == '__main__':
    main()