# Vizite öncesi hasta önceliklendirme

BİLM321 Makine Öğrenmesi final projesi. Hastaların ölçümlerine bakıp önceliklerini
(Düşük, Orta, Yüksek) K-means ile tahmin eder. Veri sentetiktir, gerçek hasta verisi yoktur.
Ders projesidir, doktorun ya da hemşirenin kararının yerine geçmez.

## Çalıştırma

    pip install -r requirements.txt
    python veri_uret.py
    python egit.py
    python analiz.py

## Dosyalar

- `veri_uret.py`: 1000 hastalık veri setini üretir (`data/hastalar.csv`)
- `ortak.py`: ölçüm listesi, NEWS2 hesabı, eğitim/test ayırma
- `modeller.py`: K-means sınıflandırıcı
- `egit.py`: model karşılaştırma, test, modeli kaydetme
- `analiz.py`: grafikler ve hata analizi
- `model/`: kaydedilen model
- `grafikler/`: analiz.py çıktıları

Mobil uygulama `vizite-uygulama/index.html` dosyasıdır, tarayıcıda açılır.
