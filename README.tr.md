[English](README.md) | **Türkçe**

# YOLO Multi-Task Eğitim Paneli

PyQt6 ile geliştirilmiş, Ultralytics YOLO modellerini arayüz üzerinden eğitmenizi sağlayan masaüstü uygulaması.

[⬇️ Windows için indir](https://github.com/Bybrtlu/Computer-Vision/releases/latest/download/YOLOPanel-windows-cpu.zip)

Zip dosyasını açıp `YOLOPanel.exe` dosyasını çalıştırın. Python kurmanız gerekmez. Bu sürüm yalnızca CPU ile eğitim yapar.

## 🚀 Özellikler
- **Çoklu sürüm:** YOLOv8, YOLOv9, YOLOv10, YOLO11 ve YOLO26 (her sürümde her boyut ve görev bulunmaz).
- **Görevler:** Nesne tespiti (Detection) ve segmentasyon (Segmentation).
- **Otomatik veriseti hazırlama:** Görsel ve etiketlerinizi `Train / Val / Test` olarak böler ve `yaml` dosyasını oluşturur.
- **Arka planda eğitim:** Arayüz donmaz. Eğitim ilerlemesi konsol penceresinde görünür.

## ⚙️ Kaynak koddan çalıştırma
```bash
pip install ultralytics PyQt6 pyyaml
python cvtrainingproject.py
```

## 🖥️ Kullanım
1. Model sürümünü, boyutunu (n, s, m, l, x), görevi ve cihazı seçin.
2. Epoch, görüntü boyutu ve batch değerlerini ayarlayın.
3. Görsel ve etiketlerinizin bulunduğu klasörü seçin. İçinde `classes.txt` de olmalıdır (örneği bu repoda).
4. **"Veriseti Hazırla ve Eğitimi Başlat"** butonuna basın.

## 📄 Lisans
[AGPL-3.0](LICENSE)
