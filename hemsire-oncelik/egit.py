# Üç modeli karşılaştırır, seçileni test eder ve kaydeder
import json
import os
import time
import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, f1_score, make_scorer, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from modeller import KMeansSiniflandirici
from ortak import OLCUMLER, veriyi_bol

# 1. Veriyi ayır
egitim, test = veriyi_bol()

# 2. Denenecek modeller ve ayarları
MODELLER = {
    "Dummy": (DummyClassifier(), {}),
    "K-means": (KMeansSiniflandirici(), {"model__kume_sayisi": [3, 4, 5, 6, 8, 10, 12, 16, 20]}),
    "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=42),
                      {"model__n_estimators": [100, 300], "model__max_depth": [3, 5, 8, None],
                       "model__min_samples_leaf": [1, 5]}),
}


def yuksek_recall(gercek, tahmin):  # acil hastaların kaçını bulduk?
    return recall_score(gercek, tahmin, labels=["Yüksek"], average="macro", zero_division=0)


# 3. Hepsini aynı 5 katlı çapraz doğrulama ile dene
katlar = StratifiedKFold(5, shuffle=True, random_state=42)
olcutler = {"f1": "f1_macro", "recall": make_scorer(yuksek_recall), "dogruluk": "accuracy"}
sonuclar = {}
for ad, (model, ayarlar) in MODELLER.items():
    boru = Pipeline([("doldur", SimpleImputer(strategy="median")),  # boşlukları medyanla doldur
                     ("olcekle", StandardScaler()),                 # ölçümleri aynı ölçeğe getir
                     ("model", model)])
    baslangic = time.time()
    arama = GridSearchCV(boru, ayarlar, cv=katlar, scoring=olcutler, refit="f1")
    arama.fit(egitim[OLCUMLER], egitim["oncelik"])
    sonuclar[ad] = arama

    print(f"\n{ad}: arama {time.time() - baslangic:.2f} sn, eğitim {arama.refit_time_:.3f} sn, {arama.best_params_}")
    for olcut in olcutler:
        ortalama = arama.cv_results_[f"mean_test_{olcut}"][arama.best_index_]
        sapma = arama.cv_results_[f"std_test_{olcut}"][arama.best_index_]
        print(f"  {olcut}: {ortalama:.3f} ± {sapma:.3f}")

print("\nKüme sayısına göre K-means:")
s = sonuclar["K-means"].cv_results_
for ayar, f1, sapma, recall in zip(s["params"], s["mean_test_f1"], s["std_test_f1"], s["mean_test_recall"]):
    print(f"  {ayar['model__kume_sayisi']:2d} küme: F1 {f1:.3f} ± {sapma:.3f}, Yüksek recall {recall:.3f}")

# 4. K-means en fazla 0,03 gerideyse onu seç
fark = sonuclar["Random Forest"].best_score_ - sonuclar["K-means"].best_score_
secilen = "K-means" if fark <= 0.03 else "Random Forest"
model = sonuclar[secilen].best_estimator_

# 5. Seçilen modeli test et
gercek = test["oncelik"].to_numpy()
tahmin = model.predict(test[OLCUMLER])
f1 = f1_score(gercek, tahmin, average="macro")
recall = yuksek_recall(gercek, tahmin)
auc = roc_auc_score(gercek, model.predict_proba(test[OLCUMLER]), multi_class="ovr")
print(f"\nSeçilen: {secilen}\nTest: F1 {f1:.3f}, Yüksek recall {recall:.3f}, "
      f"doğruluk {accuracy_score(gercek, tahmin):.3f}, ROC-AUC {auc:.3f}")
print(classification_report(gercek, tahmin, digits=3))

# %95 güven aralığı: test hastalarından 1000 kez rastgele seç, skoru tekrar hesapla
rastgele = np.random.default_rng(42)
f1ler, recaller = [], []
for _ in range(1000):
    secim = rastgele.integers(0, 200, 200)
    f1ler.append(f1_score(gercek[secim], tahmin[secim], average="macro"))
    recaller.append(yuksek_recall(gercek[secim], tahmin[secim]))
print("F1 güven aralığı:", np.percentile(f1ler, [2.5, 97.5]).round(3))
print("Recall güven aralığı:", np.percentile(recaller, [2.5, 97.5]).round(3))

# 6. Modeli kaydet
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/model.joblib")
bilgi = {"model": secilen, "surum": "1.0", "olusturma": time.strftime("%Y-%m-%d"),
         "olcum_sirasi": OLCUMLER, "veri_tipi": "float64 (boşsa medyanla doldurulur)",
         "oncelikler": list(model.classes_), "ayarlar": sonuclar[secilen].best_params_,
         "test_f1": round(f1, 3), "test_yuksek_recall": round(recall, 3)}
with open("model/model_bilgi.json", "w", encoding="utf-8") as dosya:
    json.dump(bilgi, dosya, ensure_ascii=False, indent=2)
print("Model kaydedildi.")
