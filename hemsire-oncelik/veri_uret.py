# 1000 sentetik hasta üretir ve data/hastalar.csv dosyasına yazar
import os
import numpy as np
import pandas as pd
from ortak import news2

rastgele = np.random.default_rng(42)

ADLAR   = ["nabiz", "sistolik", "solunum", "spo2", "ates", "agri", "yas"]
EN_AZ   = [35, 60, 6, 75, 34.5, 0, 18]
EN_COK  = [180, 220, 40, 100, 41.5, 10, 98]

# öncelik: (hasta sayısı, ortalamalar, standart sapmalar, bilinç olasılıkları)
PROFILLER = {
    "Düşük":  (600, [80, 124, 16.5, 97, 36.9, 2, 56],    [11, 14, 2.5, 1.4, 0.45, 1.6, 16], [0.97, 0.03, 0, 0]),
    "Orta":   (270, [100, 108, 21, 94.5, 37.9, 4.5, 65], [12, 13, 3, 1.8, 0.6, 2, 14],      [0.85, 0.11, 0.04, 0]),
    "Yüksek": (130, [122, 92, 26, 90.5, 38.6, 6.5, 72],  [15, 14, 4, 2.8, 0.9, 2, 12],      [0.50, 0.27, 0.16, 0.07]),
}

hastalar = []
for oncelik, (sayi, ortalama, sapma, bilinc) in PROFILLER.items():
    for _ in range(sayi):
        degerler = np.clip(rastgele.normal(ortalama, sapma), EN_AZ, EN_COK)
        hasta = {ad: round(float(d), 1) if ad == "ates" else round(float(d)) for ad, d in zip(ADLAR, degerler)}
        hasta["bilinc"] = int(rastgele.choice(4, p=bilinc))
        hasta["news2"] = news2(hasta)  # modele verilmez, sadece karşılaştırma için
        hasta["oncelik"] = oncelik
        hastalar.append(hasta)

# Hastaları karıştır
tablo = pd.DataFrame(hastalar).sample(frac=1, random_state=1).reset_index(drop=True)

# Üç ölçümün yaklaşık %3'ünü boş bırak (gerçekte de eksik kayıt olur)
for ad in ["sistolik", "ates", "agri"]:
    tablo.loc[rastgele.random(1000) < 0.03, ad] = np.nan

tablo.insert(0, "hasta_id", range(1, 1001))
os.makedirs("data", exist_ok=True)
tablo.to_csv("data/hastalar.csv", index=False)
print(tablo["oncelik"].value_counts())
