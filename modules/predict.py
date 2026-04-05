import os
import glob
import json
import logging

import dill
import pandas as pd

path = os.environ.get('PROJECT_PATH', '.')


def load_model():
    model_files = sorted(glob.glob(f'{path}/data/models/*.pkl'))
    if not model_files:
        raise FileNotFoundError('Нет моделей в папке data/models/')
    latest_model = model_files[-1]
    with open(latest_model, 'rb') as file:
        model = dill.load(file)
    logging.info(f'Загружена модель: {latest_model}')
    return model


def load_test_data():
    test_files = glob.glob(f'{path}/data/test/*.json')
    records = []
    for file in test_files:
        with open(file, 'r') as f:
            records.append(json.load(f))
    df = pd.DataFrame(records)
    logging.info(f'Загружено объектов для предсказания: {len(df)}')
    return df


def save_predictions(df: pd.DataFrame):
    from datetime import datetime
    filename = f'{path}/data/predictions/preds_{datetime.now().strftime("%Y%m%d%H%M")}.csv'
    df.to_csv(filename, index=False)
    logging.info(f'Предсказания сохранены: {filename}')


def predict():
    model = load_model()
    df = load_test_data()
    df['price_category'] = model.predict(df)
    save_predictions(df)


if __name__ == '__main__':
    predict()