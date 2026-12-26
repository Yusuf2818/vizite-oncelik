# Rapordaki Şekil 1-11'i çizer ve hata analizini ekrana yazar (önce egit.py çalışmalı)
import os
import time
import joblib
import matplotlib
matplotlib.use("Agg")  # pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, auc, precision_recall_curve, roc_curve, silhouette_score
from sklearn.model_selection import StratifiedKFold, learning_curve, validation_curve
from ortak import OLCUMLER, ONCELIKLER, veriyi_bol

RENK = {"Düşük": "#2f9e5b", "Orta": "#e8962e", "Yüksek": "#d64545"}
AD = dict(zip(OLCUMLER, ["Nabız", "Sistolik tansiyon", "Solunum sayısı", "SpO₂", "Ateş", "Bilinç", "Ağrı skoru", "Yaş"]))
os.makedirs("grafikler", exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})

egitim, test = veriyi_bol()
egitim_x, egitim_y = egitim[OLCUMLER], egitim["oncelik"]
test_x, test_y = test[OLCUMLER], test["oncelik"]
model = joblib.load("model/model.joblib")  # doldur + olcekle + K-means
kmeans = model["model"]
hazir_x = model[:-1].transform(egitim_x)   # doldurulmuş ve ölçeklenmiş eğitim verisi
orman = clone(model).set_params(model=RandomForestClassifier(  # egit.py'nin bulduğu en iyi ayarlar
    n_estimators=300, max_depth=8, class_weight="balanced", random_state=42))
katlar = StratifiedKFold(5, shuffle=True, random_state=42)


def kaydet(dosya, baslik):
    plt.suptitle(baslik)
    plt.tight_layout()
    plt.savefig(f"grafikler/{dosya}.png")
    plt.close()


def yaz(eksen, baslik, x, y):
    eksen.set(title=baslik, xlabel=x, ylabel=y)
    if eksen.get_legend_handles_labels()[0]:
        eksen.legend()


# Şekil 1: sınıf sayıları
sayilar = egitim_y.value_counts()[ONCELIKLER]
plt.figure(figsize=(5, 3.4))
plt.bar_label(plt.bar(ONCELIKLER, sayilar, color=RENK.values()))
plt.margins(y=0.1)
yaz(plt.gca(), "", "Öncelik sınıfı", "Hasta sayısı")
kaydet("sekil01_sinif_dagilimi", "Şekil 1. Eğitim kümesinde hedef sınıf dağılımı")

# Şekil 2 ve 4: dağılımlar ve kutu grafikleri
for tur in ["dagilim", "kutu"]:
    _, eksenler = plt.subplots(2, 4, figsize=(13, 6))
    for eksen, olcum in zip(eksenler.ravel(), OLCUMLER):
        gruplar = [egitim.loc[egitim_y == o, olcum].dropna() for o in ONCELIKLER]
        if tur == "dagilim":
            for oncelik, grup in zip(ONCELIKLER, gruplar):
                eksen.hist(grup, bins=20, alpha=0.55, color=RENK[oncelik], label=oncelik)
        else:
            eksen.boxplot(gruplar, tick_labels=ONCELIKLER)
        eksen.set_title(AD[olcum])
    if tur == "dagilim":
        eksenler[0, 0].legend()
        kaydet("sekil02_dagilimlar", "Şekil 2. Özniteliklerin sınıflara göre dağılımı (eğitim kümesi)")
    else:
        kaydet("sekil04_kutu", "Şekil 4. Sınıflara göre kutu grafikleri ve aykırı değerler (eğitim kümesi)")

# Şekil 3: korelasyon
iliski = egitim_x.corr()
plt.figure(figsize=(7, 6))
plt.imshow(iliski, cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(label="Pearson korelasyonu")
plt.xticks(range(8), AD.values(), rotation=45, ha="right")
plt.yticks(range(8), AD.values())
for i in range(8):
    for j in range(8):
        plt.text(j, i, f"{iliski.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.grid(False)
kaydet("sekil03_korelasyon", "Şekil 3. Öznitelikler arası korelasyon (eğitim kümesi)")

# Şekil 5: Elbow ve Silhouette
kumeler = range(2, 13)
denemeler = [KMeans(k, n_init=10, random_state=42).fit(hazir_x) for k in kumeler]
_, (sol, sag) = plt.subplots(1, 2, figsize=(10, 3.8))
sol.plot(kumeler, [d.inertia_ for d in denemeler], "o-")
sag.plot(kumeler, [silhouette_score(hazir_x, d.labels_) for d in denemeler], "o-", color="tab:green")
yaz(sol, "Elbow yöntemi", "Küme sayısı (k)", "Inertia (küme içi kareler toplamı)")
yaz(sag, "Silhouette skoru", "Küme sayısı (k)", "Silhouette")
kaydet("sekil05_kmeans_k", "Şekil 5. K-means için küme sayısı incelemesi (eğitim kümesi)")

# Şekil 6: öğrenme eğrileri (veri arttıkça skor)
_, eksenler = plt.subplots(1, 2, figsize=(11, 4))
for eksen, ad, m in zip(eksenler, ["K-means", "Random Forest"], [model, orman]):
    n, egitim_f1, dogrulama_f1 = learning_curve(m, egitim_x, egitim_y, cv=katlar, scoring="f1_macro",
                                                train_sizes=np.linspace(0.2, 1, 6))
    for skor, etiket in [(egitim_f1, "Eğitim"), (dogrulama_f1, "Doğrulama (CV)")]:
        ort, sapma = skor.mean(axis=1), skor.std(axis=1)
        eksen.plot(n, ort, "o-", label=etiket)
        eksen.fill_between(n, ort - sapma, ort + sapma, alpha=0.2)
        print(f"Öğrenme eğrisi, {ad}, {etiket}: {ort.round(3)}")
    eksen.set_ylim(0.4, 1.02)
    yaz(eksen, ad, "Eğitim örneği sayısı", "F1-macro")
kaydet("sekil06_ogrenme_egrileri", "Şekil 6. Öğrenme eğrileri")

# Şekil 7: doğrulama eğrileri (ayar değiştikçe skor)
_, eksenler = plt.subplots(1, 2, figsize=(11, 4))
for eksen, baslik, m, ayar, degerler in [
        (eksenler[0], "Random Forest: ağaç derinliği", orman, "max_depth", [2, 3, 4, 5, 6, 8, 10, 15, 20]),
        (eksenler[1], "K-means: küme sayısı", model, "kume_sayisi", [2, 3, 4, 5, 6, 8, 10, 12, 16, 20])]:
    skorlar = validation_curve(m, egitim_x, egitim_y, param_name="model__" + ayar, param_range=degerler,
                               cv=katlar, scoring="f1_macro")
    for skor, etiket in zip(skorlar, ["Eğitim", "Doğrulama (CV)"]):
        eksen.plot(degerler, skor.mean(axis=1), "o-", label=etiket)
        print(f"{baslik}, {etiket}: {skor.mean(axis=1).round(3)}")
    yaz(eksen, baslik, ayar, "F1-macro")
kaydet("sekil07_dogrulama_egrileri", "Şekil 7. Doğrulama eğrileri (hiperparametre etkisi)")

# Şekil 8: karışıklık matrisi
tahmin, olasilik = model.predict(test_x), model.predict_proba(test_x)
ConfusionMatrixDisplay.from_predictions(test_y, tahmin, cmap="Blues", colorbar=False)
plt.grid(False)
yaz(plt.gca(), "", "Tahmin edilen öncelik", "Gerçek öncelik")
kaydet("sekil08_karisiklik_matrisi", "Şekil 8. Karışıklık matrisi (test, K-means)")

# Şekil 9: ROC ve PR eğrileri
_, (sol, sag) = plt.subplots(1, 2, figsize=(11, 4.2))
for i, oncelik in enumerate(ONCELIKLER):
    yanlis, dogru, _ = roc_curve(test_y == oncelik, olasilik[:, i])
    kesinlik, duyarlilik, _ = precision_recall_curve(test_y == oncelik, olasilik[:, i])
    sol.plot(yanlis, dogru, color=RENK[oncelik], label=f"{oncelik} (AUC={auc(yanlis, dogru):.3f})")
    sag.plot(duyarlilik, kesinlik, color=RENK[oncelik], label=f"{oncelik} (AP≈{auc(duyarlilik, kesinlik):.3f})")
sol.plot([0, 1], [0, 1], "k--", lw=1)
yaz(sol, "ROC eğrileri (bire karşı hepsi)", "Yanlış pozitif oranı", "Doğru pozitif oranı (duyarlılık)")
yaz(sag, "Kesinlik–duyarlılık eğrileri", "Duyarlılık (recall)", "Kesinlik (precision)")
kaydet("sekil09_roc_pr", "Şekil 9. ROC ve PR eğrileri (test kümesi)")

# Şekil 10: hangi ölçüm önemli? Ölçümü karıştır, skor ne kadar düşüyor bak
sonuc = permutation_importance(model, test_x, test_y, scoring="f1_macro", n_repeats=30, random_state=42)
onem = pd.DataFrame({"onem": sonuc.importances_mean, "sapma": sonuc.importances_std}, index=AD.values()).sort_values("onem")
plt.figure(figsize=(7, 4))
plt.barh(onem.index, onem["onem"], xerr=onem["sapma"], color="#0f4c5c")
plt.xlabel("F1-macro düşüşü (karıştırıldığında)")
kaydet("sekil10_permutasyon_onemi", "Şekil 10. Permütasyon önemi (test kümesi)")

# Şekil 11: hastalar ve küme merkezleri iki boyutta
merkezler = kmeans.kmeans_.cluster_centers_
pca = PCA(2, random_state=42).fit(hazir_x)
nokta, merkez = pca.transform(hazir_x), pca.transform(merkezler)
plt.figure(figsize=(6.5, 5))
for oncelik in ONCELIKLER:
    secim = (egitim_y == oncelik).to_numpy()
    plt.scatter(nokta[secim, 0], nokta[secim, 1], s=9, alpha=0.5, c=RENK[oncelik], label=f"Gerçek: {oncelik}")
plt.scatter(merkez[:, 0], merkez[:, 1], marker="X", s=220, c=[RENK[a] for a in kmeans.kume_adlari_],
            edgecolors="black", label="Küme merkezi")
oran = pca.explained_variance_ratio_ * 100
yaz(plt.gca(), "", f"PC1 (varyansın %{oran[0]:.0f}'i)", f"PC2 (%{oran[1]:.0f})")
kaydet("sekil11_kmeans_pca", "Şekil 11. K-means merkezleri (k=12) ve hastalar, PCA 2B")

# Ekrana yazılan tablolar
q1, q3 = egitim_x.quantile(0.25), egitim_x.quantile(0.75)
aykiri = (egitim_x < q1 - 1.5 * (q3 - q1)) | (egitim_x > q3 + 1.5 * (q3 - q1))
print("\nAykırı değer sayıları:\n", aykiri.sum())
print("\nÖlçümlerin önemi:\n", onem.round(4)[::-1])

test = test.assign(tahmin=tahmin, dogru=tahmin == test_y, eksik=test_x.isna().any(axis=1),
                   yas_grubu=pd.cut(test["yas"], [0, 50, 70, 120], labels=["50 altı", "50-70", "70 üstü"]))
print("\nYanlış tahminler:\n", test[~test["dogru"]].drop(columns=["dogru", "eksik", "yas_grubu"]).to_string())
for grup in ["yas_grubu", "eksik"]:
    print("\n", test.groupby(grup, observed=True)["dogru"].agg(["count", "mean"]).round(3))

tablo = pd.DataFrame(model["olcekle"].inverse_transform(merkezler), columns=OLCUMLER).round(1)
tablo["oncelik"], tablo["hasta"] = kmeans.kume_adlari_, np.bincount(kmeans.kmeans_.labels_)
print("\nKüme merkezleri:\n", tablo.sort_values("oncelik").to_string())

baslangic = time.time()
for _ in range(200):
    model.predict_proba(test_x.iloc[[0]])
print(f"\nBir hastanın tahmini: {(time.time() - baslangic) / 200 * 1000:.2f} ms")
