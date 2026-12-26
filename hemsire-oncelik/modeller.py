# K-means ile öncelik tahmini: önce hastaları grupla, sonra her gruba bir öncelik adı ver
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans


class KMeansSiniflandirici(ClassifierMixin, BaseEstimator):
    def __init__(self, kume_sayisi=12):
        self.kume_sayisi = kume_sayisi

    # Öğrenme
    def fit(self, olcumler, oncelikler):
        oncelikler = pd.Series(np.array(oncelikler))
        self.classes_ = np.unique(oncelikler)

        # 1. Hastaları grupla (öncelikler burada kullanılmıyor)
        self.kmeans_ = KMeans(n_clusters=self.kume_sayisi, n_init=10, random_state=42).fit(olcumler)

        # 2. Her kümeye, içinde en çok görülen önceliğin adını ver
        adlar = oncelikler.groupby(self.kmeans_.labels_).agg(lambda kume: kume.mode()[0])
        self.kume_adlari_ = adlar.to_numpy()
        return self

    # Tahmin: en yakın kümenin adı
    def predict(self, olcumler):
        return self.kume_adlari_[self.kmeans_.predict(olcumler)]

    # Olasılık: yakın olan küme daha yüksek puan alır, puanların toplamı 1 olur
    def predict_proba(self, olcumler):
        puan = np.exp(-self.kmeans_.transform(olcumler))
        puan = puan / puan.sum(axis=1, keepdims=True)
        return np.column_stack([puan[:, self.kume_adlari_ == ad].sum(axis=1) for ad in self.classes_])
