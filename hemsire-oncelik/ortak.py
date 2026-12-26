# Diğer dosyaların ortak kullandığı bilgiler
import pandas as pd
from sklearn.model_selection import train_test_split

OLCUMLER = ["nabiz", "sistolik", "solunum", "spo2", "ates", "bilinc", "agri", "yas"]
ONCELIKLER = ["Düşük", "Orta", "Yüksek"]

# NEWS2 tablosu: (sınırlar, puanlar). Örnek: nabız 40 ve altıysa 3 puan, 41-50 arası 1 puan
NEWS2 = {
    "solunum":  ([8, 11, 20, 24],       [3, 1, 0, 2, 3]),
    "spo2":     ([91, 93, 95],          [3, 2, 1, 0]),
    "sistolik": ([90, 100, 110, 219],   [3, 2, 1, 0, 3]),
    "nabiz":    ([40, 50, 90, 110, 130], [3, 1, 0, 1, 2, 3]),
    "bilinc":   ([0],                   [0, 3]),
    "ates":     ([35, 36, 38, 39],      [3, 1, 0, 1, 2]),
}


def news2(hasta):
    toplam = 0
    for olcum, (sinirlar, puanlar) in NEWS2.items():
        sira = sum(hasta[olcum] > sinir for sinir in sinirlar)  # değer kaç sınırı geçti?
        toplam += puanlar[sira]
    return toplam


def veriyi_bol():
    hastalar = pd.read_csv("data/hastalar.csv")
    # %80 eğitim, %20 test. stratify: öncelik oranları iki tarafta da aynı kalır
    return train_test_split(hastalar, test_size=0.20, stratify=hastalar["oncelik"], random_state=42)
