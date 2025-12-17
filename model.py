import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import datasets, transforms, models
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# --- 1. AYARLAR ---

# True: Hazır ImageNet ağırlıklarını kullanır (Transfer Learning)
# False: Modeli sıfırdan eğitir
USE_TRANSFER_LEARNING = True

# Klasör yolu
# IMPORTANT: Ensure the 'unzipped_dataset' directory exists by running the unzip cell (e.g., cell_id: ec556521 or 325cf65e) first
# and that DATA_DIR is correctly set (e.g., cell_id: f761d873).
DATA_DIR = "/content/unzipped_dataset"

NUM_EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0005

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- SİSTEM AYARLARI ---")
print(f"Cihaz: {device}")
print(f"Model: Inception V3")
print(f"Mod: {'Transfer Learning' if USE_TRANSFER_LEARNING else 'Sıfırdan Eğitim'}")
print("-" * 30)

# --- 2. VERİ HAZIRLAMA ---

try:
    # Veri setini yükle
    raw_dataset = datasets.ImageFolder(DATA_DIR)
    classes = raw_dataset.classes
    num_classes = len(classes)
    print(f"Sınıflar Bulundu: {classes}")
except Exception as e:
    print(f"HATA: Veri seti okunamadı. Lütfen 'DATA_DIR' yolunu kontrol edin.\nHata: {e}")
    exit()

# Veri Bölme (%70 Train, %15 Val, %15 Test)
total_len = len(raw_dataset)
train_len = int(total_len * 0.70)
val_len = int(total_len * 0.15)
test_len = total_len - train_len - val_len

train_subset, val_subset, test_subset = random_split(
    raw_dataset, [train_len, val_len, test_len],
    generator=torch.Generator().manual_seed(42)
)

# -------------------------------
# VERİ DAĞILIMI TABLOSU (BASKI)
# -------------------------------

def print_dataset_distribution(full_ds, tr_sub, val_sub, te_sub, class_names):
    stats = {cls: {'Total': 0, 'Train': 0, 'Val': 0, 'Test': 0} for cls in class_names}

    # Full dataset toplam sayıları
    for idx, (_, label) in enumerate(full_ds):
        cls = class_names[label]
        stats[cls]['Total'] += 1

    # Train/val/test subset sayıları
    for idx in tr_sub.indices:
        stats[class_names[full_ds.targets[idx]]]['Train'] += 1
    for idx in val_sub.indices:
        stats[class_names[full_ds.targets[idx]]]['Val'] += 1
    for idx in te_sub.indices:
        stats[class_names[full_ds.targets[idx]]]['Test'] += 1

    # Yazdırma
    print(f"{'Class':<30} {'Total':<7} {'Train':<7} {'Val':<7} {'Test':<7}")
    print("-" * 65)

    total_total = total_train = total_val = total_test = 0

    for cls in class_names:
        t = stats[cls]
        print(f"{cls:<30} {t['Total']:<7} {t['Train']:<7} {t['Val']:<7} {t['Test']:<7}")

        total_total += t['Total']
        total_train += t['Train']
        total_val += t['Val']
        total_test += t['Test']

    print("-" * 65)
    print(f"{'GENEL TOPLAM':<30} {total_total:<7} {total_train:<7} {total_val:<7} {total_test:<7}")


print("\n--- VERİ SETİ DAĞILIM TABLOSU ---")
print_dataset_distribution(raw_dataset, train_subset, val_subset, test_subset, classes)


# Tablo Fonksiyonu
def create_table(full_ds, tr_sub, val_sub, te_sub, class_names):
    stats = {cls: {'Train': 0, 'Val': 0, 'Test': 0} for cls in class_names}
    def fill(subset, col):
        for idx in subset.indices:
            label = full_ds.targets[idx]
            stats[class_names[label]][col] += 1
    fill(tr_sub, 'Train')
    fill(val_sub, 'Val')
    fill(te_sub, 'Test')

    df = pd.DataFrame.from_dict(stats, orient='index')
    df['Total'] = df.sum(axis=1)
    df = df[['Total', 'Train', 'Val', 'Test']]
    df.loc['GENEL TOPLAM'] = df.sum()
    return df

print("\n--- Veri Seti Dağılım Tablosu ---")
print(create_table(raw_dataset, train_subset, val_subset, test_subset, classes))
print("-" * 50)

# --- INCEPTION V3 İÇİN TRANSFORMLAR (299x299) ---
# Inception V3 modeli 299x299 giriş boyutu ister.

train_transforms = transforms.Compose([
    transforms.Resize((299, 299)), # ÖNEMLİ: Inception boyutu
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_test_transforms = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Wrapper Class
class TransformSubset(Dataset):
    def _init_(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
    def _getitem_(self, index):
        x, y = self.subset[index]
        if self.transform: x = self.transform(x)
        return x, y
    def _len_(self):
        return len(self.subset)

train_data = TransformSubset(train_subset, transform=train_transforms)
val_data = TransformSubset(val_subset, transform=val_test_transforms)
test_data = TransformSubset(test_subset, transform=val_test_transforms)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# --- 3. MODEL MİMARİSİ (INCEPTION V3) ---

if USE_TRANSFER_LEARNING:
    print("\n--- Model: Pretrained Inception V3 ---")
    # Ağırlıkları indiriyoruz
    model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)

    # Özellik çıkarma katmanlarını dondur (Eğitilmesin)
    for param in model.parameters():
        param.requires_grad = False

    # Aux Logits kapatıyoruz (Eğitim döngüsünü basitleştirmek için)
    model.aux_logits = False

    # Son katmanı (fc) değiştiriyoruz. Inception'da classifier 'fc' olarak adlandırılır.
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

else:
    print("\n--- Model: Inception V3 (Sıfırdan / Weights=None) ---")
    # Ağırlıksız saf model
    model = models.inception_v3(weights=None, num_classes=num_classes)
    # Aux Logits'i kapatıyoruz, loss hesaplamayı basitleştirir
    model.aux_logits = False

model = model.to(device)

# Model Detayı
print(f"Model çıkış katmanı (FC) sınıf sayısına göre ayarlandı: {num_classes}")
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Toplam Parametre: {total_params:,}")
print(f"Eğitilebilir Parametre: {trainable_params:,}")
print("-" * 40)

# Add this line to print the model architecture
print("\n--- Model Mimarisi ---")
print(model)
print("-" * 40)

# --- 4. OPTIMIZER VE EĞİTİM ---

criterion = nn.CrossEntropyLoss()

# Sadece eğitilebilir parametreleri optimizera veriyoruz
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

print(f"\n--- Eğitim Başlıyor ({NUM_EPOCHS} Epoch) ---")
start_time = time.time()

for epoch in range(NUM_EPOCHS):
    # --- TRAIN ---
    model.train()
    run_loss, correct, total = 0.0, 0, 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        # Inception model.aux_logits=False yaptığımız için tek çıktı verir
        outputs = model(inputs)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        run_loss += loss.item() * inputs.size(0)
        _, pred = torch.max(outputs, 1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)

    ep_loss = run_loss / len(train_loader.dataset)
    ep_acc = 100 * correct / total

    # --- VALIDATION ---
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
            _, pred = torch.max(outputs, 1)
            val_correct += (pred == labels).sum().item()
            val_total += labels.size(0)

    ep_val_loss = val_loss / len(val_loader.dataset)
    ep_val_acc = 100 * val_correct / val_total

    history['train_loss'].append(ep_loss)
    history['train_acc'].append(ep_acc)
    history['val_loss'].append(ep_val_loss)
    history['val_acc'].append(ep_val_acc)

    print(f"Epoch {epoch+1:02d}/{NUM_EPOCHS} | "
          f"Train Loss: {ep_loss:.4f} Acc: {ep_acc:.2f}% | "
          f"Val Loss: {ep_val_loss:.4f} Acc: {ep_val_acc:.2f}%")

print(f"\nEğitim Tamamlandı. Süre: {(time.time() - start_time)/60:.2f} dk")

# --- 5. GRAFİKLER VE SONUÇLAR ---

# Loss ve Accuracy Grafikleri
plt.figure(figsize=(14, 5))
epochs_range = range(1, NUM_EPOCHS + 1)

plt.subplot(1, 2, 1)
plt.plot(epochs_range, history['train_loss'], 'b-o', label='Train Loss')
plt.plot(epochs_range, history['val_loss'], 'r-o', label='Val Loss')
plt.title('Loss Grafiği')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, history['train_acc'], 'b-o', label='Train Acc')
plt.plot(epochs_range, history['val_acc'], 'r-o', label='Val Acc')
plt.title('Accuracy Grafiği')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)
plt.show()

# Test Raporu ve Confusion Matrix
print("\n--- Test Raporu ---")
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = outputs.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print(classification_report(all_labels, all_preds, target_names=classes))

# Confusion Matrix Görselleştirme
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title('Confusion Matrix')
plt.ylabel('Gerçek Sınıf')
plt.xlabel('Tahmin Edilen Sınıf')
plt.show()

# --- 6. ÖZEL GÖRSELLEŞTİRME: HER SINIFTAN 2 ÖRNEK (TOPLAM ~6) ---
print("\n--- Örnek Tahminler (Her sınıftan 2 tane) ---")

def unnormalize(tensor):
    tensor = tensor.cpu().clone()
    # ImageNet normalization değerleri
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = tensor * std + mean
    return tensor.clamp(0, 1)

# Her sınıftan 2 örnek bulana kadar test setini tara
examples_per_class = {cls: [] for cls in classes}
found_counts = {cls: 0 for cls in classes}
target_count = 2 # Her sınıftan kaç tane istendiği

model.eval()
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        for i in range(len(labels)):
            lbl = labels[i].item()
            cls_name = classes[lbl]

            if found_counts[cls_name] < target_count:
                # Resmi ve tahmini sakla
                img_unnorm = unnormalize(inputs[i])
                pred_name = classes[preds[i].item()]
                examples_per_class[cls_name].append((img_unnorm, pred_name))
                found_counts[cls_name] += 1

        # Eğer hepsinden yeterince bulduysak döngüyü kır
        if all(c >= target_count for c in found_counts.values()):
            break

# Görselleri Çizdir
# Toplam plot sayısı = Sınıf Sayısı * 2
total_plots = len(classes) * target_count
cols = target_count
rows = len(classes)

plt.figure(figsize=(4 * cols, 4 * rows)) # Dinamik boyut
plot_idx = 1

for cls_name in classes:
    imgs = examples_per_class[cls_name]
    for img_tensor, pred_name in imgs:
        ax = plt.subplot(rows, cols, plot_idx)
        img_np = img_tensor.permute(1, 2, 0).numpy()
        plt.imshow(img_np)

        # Renk ayarı: Doğruysa Yeşil, Yanlışsa Kırmızı
        color = 'green' if cls_name == pred_name else 'red'

        plt.title(f"Gerçek: {cls_name}\nTahmin: {pred_name}", color=color, fontsize=10)
        plt.axis('off')
        plot_idx += 1

plt.tight_layout()
plt.show()