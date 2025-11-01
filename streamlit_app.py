
import streamlit as st
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = './kmeans_model.joblib'
SCALER_PATH = './scaler.joblib'
IMPUTER_PATH = './imputer.joblib'
PROFILES_PATH = './artifacts/cluster_profiles.csv'

@st.cache_resource
def load_artifacts():
    kmeans = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    imputer = joblib.load(IMPUTER_PATH)
    profiles = pd.read_csv(PROFILES_PATH, index_col=0)
    return kmeans, scaler, imputer, profiles

kmeans, scaler, imputer, profiles = load_artifacts()

st.title('Сегментация клиентов банка — KMeans')
st.write('Введите характеристики клиента (примерные средние значения в датасете)')

feature_names = list(profiles.columns)
user_input = {}
for feat in feature_names:

    mean_val = float(profiles[feat].mean())
    user_input[feat] = st.number_input(feat, value=round(mean_val, 2))

if st.button('Классифицировать'):
    X = np.array([user_input[feat] for feat in feature_names]).reshape(1, -1)
    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)
    cluster = kmeans.predict(X_scaled)[0]

    st.success(f'Клиент отнесён к кластеру: {cluster}')
    st.write('Описание кластера (средние значения признаков)')
    st.dataframe(profiles.loc[cluster:cluster].T)

    st.write('---')
    st.write('**Интерпретация сегмента:**')

    descriptions = {
        0: 'Активные пользователи: высокий баланс и частые транзакции.',
        1: 'Экономные пользователи: низкие расходы, стабильные остатки.',
        2: 'Кредитно-напряжённые: высокий долг и высокий лимит использования.'
    }
    desc = descriptions.get(cluster, 'Описание не настроено — проверьте README и cluster_profiles.csv')
    st.write(desc)
