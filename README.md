# InceptionV3 ile Elma Hastalığı Sınıflandırma (PlantVillage)

Bu proje, PlantVillage veri setindeki Elma (Apple) sınıflarını sınıflandırmak için **Inception V3** mimarisini kullanır. Proje kapsamında iki farklı eğitim stratejisi karşılaştırılmıştır:

1.  **Sıfırdan Eğitim (Training from Scratch):** Model ağırlıkları rastgele başlatılarak eğitilmiştir.
2.  **Transfer Learning:** ImageNet üzerinde önceden eğitilmiş ağırlıklar kullanılarak (Feature Extraction) son katman eğitilmiştir.

## Gereksinimler

Proje aşağıdaki Python kütüphanelerini gerektirir:

- Python 3.x
- **PyTorch** (`torch`, `torchvision`)
- **Pandas** (`pandas`)
- **NumPy** (`numpy`)
- **Matplotlib** (`matplotlib`)
- **Seaborn** (`seaborn`)
- **Scikit-learn** (`sklearn`)

Kurulum için:
```bash
pip install torch torchvision pandas numpy matplotlib seaborn scikit-learn
```

## Kullanım

Eğitim modunu değiştirmek için `model.py` dosyasındaki ayarı güncelleyebilirsiniz:

```python
# model.py içinde:

# Transfer Learning kullanmak için:
USE_TRANSFER_LEARNING = True

# Sıfırdan eğitim için:
USE_TRANSFER_LEARNING = False
```

Kodu çalıştırmak için:
```bash
python model.py
```

---

## Sonuçların Karşılaştırılması

Aşağıda, sıfırdan eğitim ve transfer learning yöntemlerinin performans karşılaştırmaları yer almaktadır.

### 1. Sıfırdan Eğitim (Training from Scratch)

Sıfırdan eğitimde model, görsel özellikleri sıfırdan öğrenmeye çalıştığı için genellikle daha fazla veriye ve süreye ihtiyaç duyar.

| Metrik | Grafik |
| :--- | :--- |
| **Loss & Accuracy** | ![Scratch Loss Accuracy](images/scratchlossaccuracy.png) |
| **Confusion Matrix** | ![Scratch Matrix](images/scratchmatrix.png) |
| **Örnek Sonuçlar** | ![Scratch Results](images/scratchresult.png) |

### 2. Transfer Learning (Pre-trained Inception V3)

Transfer learning ile model, ImageNet'ten öğrendiği güçlü görsel özellikleri kullanarak çok daha hızlı yakınsar ve genellikle daha yüksek doğruluk (accuracy) değerlerine ulaşır.

| Metrik | Grafik |
| :--- | :--- |
| **Loss & Accuracy** | ![Transfer Learning Loss Accuracy](images/transfer%20learninglossaccuracy.png) |
| **Confusion Matrix** | ![Transfer Learning Matrix](images/transferlearningmatrix.png) |
| **Örnek Sonuçlar** | ![Transfer Learning Results](images/transferlearningresult.png) |

## Sonuç ve Değerlendirme

Grafiklerden de görülebileceği üzere, **Transfer Learning** yöntemi özellikle veri setinin kısıtlı olduğu durumlarda veya hızlı sonuç almak istendiğinde çok daha stabil ve başarılı sonuçlar vermektedir. Sıfırdan eğitimde modelin overfit olma ihtimali daha yüksektir ve loss değerlerinin düşmesi daha uzun sürer.
