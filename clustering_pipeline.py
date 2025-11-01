
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import joblib
import os

DATA_PATH = 'CC GENERAL.csv'
MODEL_PATH = './kmeans_model.joblib'
SCALER_PATH = './scaler.joblib'


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def preprocess(df, impute_strategy='median'):

    df_clean = df.copy()
    if 'CUST_ID' in df_clean.columns:
        df_clean = df_clean.drop(columns=['CUST_ID'])

    imputer = SimpleImputer(strategy=impute_strategy)
    X_imputed = imputer.fit_transform(df_clean)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    return X_scaled, imputer, scaler


def find_best_k(X, k_range=range(2,11)):
    inertias = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))

    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(list(k_range), inertias, '-o')
    plt.title('Elbow method (Inertia)')
    plt.xlabel('k')
    plt.subplot(1,2,2)
    plt.plot(list(k_range), silhouettes, '-o')
    plt.title('Silhouette scores')
    plt.xlabel('k')
    plt.tight_layout()
    plt.savefig('k_selection.png')

    best_k = int(np.argmax(silhouettes) + k_range.start) if hasattr(k_range, 'start') else int(np.argmax(silhouettes)+2)
    return best_k, inertias, silhouettes


def train_kmeans(X, n_clusters):
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=50)
    labels = km.fit_predict(X)
    return km, labels


if __name__ == '__main__':
    os.makedirs('./artifacts', exist_ok=True)
    df = load_data()
    print('Loaded data shape:', df.shape)

    X_scaled, imputer, scaler = preprocess(df)
    print('Preprocessing done. Shape:', X_scaled.shape)

    best_k, inertias, silhouettes = find_best_k(X_scaled, range(2,11))
    print('Best k (by silhouette):', best_k)

    kmeans_model, labels = train_kmeans(X_scaled, best_k)

    joblib.dump(kmeans_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(imputer, './imputer.joblib')
    print('Models saved:', MODEL_PATH, SCALER_PATH)

    df_no_id = df.copy()
    if 'CUST_ID' in df_no_id.columns:
        df_no_id = df_no_id.drop(columns=['CUST_ID'])

    df_no_id['cluster'] = labels
    cluster_profiles = df_no_id.groupby('cluster').mean()
    cluster_profiles.to_csv('./artifacts/cluster_profiles.csv')
    print('Cluster profiles saved to ./artifacts/cluster_profiles.csv')
