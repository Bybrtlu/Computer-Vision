[English](README.md) | **Türkçe**

# YOLO Multi-Task Eğitim Paneli

PyQt6 ile geliştirilmiş, Ultralytics YOLO modellerini arayüz üzerinden eğitmenizi sağlayan masaüstü uygulaması.

![Uygulama görüntüsü](screenshot.png)

[⬇️ Windows için indir](https://github.com/Bybrtlu/Computer-Vision/releases/latest/download/YOLOPanel-windows-cpu.zip)

Zip dosyasını açıp `YOLOPanel.exe` dosyasını çalıştırın. Python kurmanız gerekmez. Bu sürüm yalnızca CPU ile eğitim yapar.

## 🚀 Özellikler
- **Çoklu sürüm:** YOLOv8, YOLOv9, YOLOv10, YOLO11 ve YOLO26 (her sürümde her boyut ve görev bulunmaz).
- **Görevler:** Nesne tespiti (Detection) ve segmentasyon (Segmentation).
- **Otomatik veriseti hazırlama:** Görsel ve etiketlerinizi `Train / Val / Test` olarak böler ve `yaml` dosyasını oluşturur.
- **Arka planda eğitim:** Arayüz donmaz. Epoch, precision, recall ve mAP değerleri canlı görünür, eğitim durdurulabilir.

## ⚡ GPU ile eğitim
NVIDIA ekran kartı ve Python 3.11-3.13 (PATH'e ekli) gerekir. **Code → Download ZIP** ile kaynağı indirip çıkarın ve `run_gpu.bat` dosyasını çalıştırın. İlk açılışta birkaç GB indirilir.

## ⚙️ Kaynak koddan çalıştırma
```bash
pip install ultralytics PyQt6 pyyaml
python cvtrainingproject.py
```

## 🖥️ Kullanım
1. Model sürümünü, boyutunu (n, s, m, l, x), görevi ve cihazı seçin.
   İsteğe bağlı: patience, optimizer, learning rate ve workers.
2. Epoch, görüntü boyutu ve batch değerlerini ayarlayın.
3. Görsel ve etiketlerinizin bulunduğu klasörü seçin. İçinde `classes.txt` de olmalıdır (örneği bu repoda).
4. **Start Training** butonuna basın.

## 📄 Lisans
[AGPL-3.0](LICENSE)
