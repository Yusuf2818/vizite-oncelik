# Vizite öncesi hasta önceliklendirme

BİLM321 Makine Öğrenmesi final projesi. Hastaların ölçümlerine bakıp önceliklerini
(Düşük, Orta, Yüksek) K-means ile tahmin eder. Veri sentetiktir, gerçek hasta verisi yoktur.
Ders projesidir, doktorun ya da hemşirenin kararının yerine geçmez.

## Çalıştırma

    cd hemsire-oncelik
    pip install -r requirements.txt
    python veri_uret.py
    python egit.py
    python analiz.py

## Dosyalar (`hemsire-oncelik/`)

- `veri_uret.py`: 1000 hastalık veri setini üretir (`data/hastalar.csv`)
- `ortak.py`: ölçüm listesi, NEWS2 hesabı, eğitim/test ayırma
- `modeller.py`: K-means sınıflandırıcı
- `egit.py`: model karşılaştırma, test, modeli kaydetme
- `analiz.py`: grafikler ve hata analizi
- `model/`: kaydedilen model
- `grafikler/`: analiz.py çıktıları

## Mobil uygulama

- `vizite-uygulama/`: ekranlar ve telefonda çalışan K-means hesabı
- `iphone-uygulama/`: aynı ekranları içeren Swift ile yazılmış iPhone uygulaması
- `.github/workflows/iphone.yml`: uygulamayı derleyip `Vizite.ipa` dosyasını oluşturur

