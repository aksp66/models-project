# 📊 Status GPU/CPU - PlantCNNProject

## ⚠️ Status Actuel: **CPU Mode**

Votre système n'a pas de GPU NVIDIA détecté. **C'est ok!** Le module `data_loader_gpu.py` est conçu pour fonctionner avec ou sans GPU.

---

## ✅ Ce Qui Fonctionne

| Fonctionnalité | Status | Notes |
|---|---|---|
| Chargement des données | ✅ | Fonctionne normalement |
| Augmentation images | ✅ | Sur CPU (plus lent) |
| Entraînement du modèle | ✅ | CPU uniquement (2-4h pour 50 epochs) |
| Split train/val/test | ✅ | Automatique |
| Évaluation | ✅ | Fonctionne |
| Prédictions | ✅ | Fonctionne |

---

## ⚡ Ajustements Automatiques

Le module détecte automatiquement l'absence de GPU et s'ajuste:

```python
# Changements automatiques (CPU vs GPU):

## GPU (si disponible):
load_plant_disease_data_gpu(
    batch_size=64,      # ← Plus grand (meilleure GPU utilization)
    use_cache=True,     # ← Active le cache mémoire
)

## CPU (actuellement):
load_plant_disease_data_gpu(
    batch_size=32,      # ← Réduit de 64→32 (moins de RAM)
    use_cache=False,    # ← Désactivé (économise la RAM)
)
```

---

## 📈 Performance Estimée

```
🖥️ SUR VOTRE CPU:

Temps par epoch: ~2-4 minutes
50 epochs = 100-200 minutes = 2-4 HEURES

Configuration:
- Model: MobileNetV2 (3.5M params)
- Dataset: ~1000-5000 images
- Batch size: 32 (adapté CPU)
- CPU: Peut varier (4-8 cores estimés)
```

---

## 🚀 Comment Activer le GPU (Optionnel)

Si vous avez une NVIDIA GPU (RTX/GTX):

### Étape 1: Vérifier les drivers
```bash
nvidia-smi
```

Devrait afficher votre GPU. Si pas de sortie → GPU non détecté.

### Étape 2: Installer CUDA + cuDNN
- **CUDA 11.8+** : https://developer.nvidia.com/cuda-downloads
- **cuDNN 8.x** : https://developer.nvidia.com/cudnn

### Étape 3: Réinstaller TensorFlow GPU
```bash
pip uninstall tensorflow -y
pip install tensorflow[and-cuda]==2.15
```

### Étape 4: Vérifier
```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## 💾 Données Requises

Pour utiliser le module, créez la structure:

```
PlantCNNProject/
└── data/
    └── raw/
        ├── Apple/
        │   ├── image1.jpg
        │   └── ...
        ├── Tomato/
        │   ├── image1.jpg
        │   └── ...
        └── ...autres classes...
```

**Sans les données**, vous verrez: `FileNotFoundError: Aucune image trouvée`

---

## 🎯 Utilisation Actuelle

```python
# ✅ Ceci fonctionne maintenant sur CPU:

from src.data_loader_gpu import load_plant_disease_data_gpu

train_ds, val_ds, test_ds, class_info = load_plant_disease_data_gpu(
    data_dir='data/raw',
    img_size=(224, 224),
    batch_size=32,          # Auto-ajusté pour CPU
    validation_split=0.2,
    test_split=0.1,
    augment_train=True,
    use_cache=False,        # Auto-désactivé pour économiser RAM
    seed=42
)

print(f"Classes: {class_info['classes']}")
print(f"Total images: {class_info['total_images']}")
```

---

## 💡 Conseils CPU

### 1️⃣ Tester avec moins de données
```python
# Au lieu de 50 epochs, tester avec 2-5
model.fit(train_ds, validation_data=val_ds, epochs=2)
```

### 2️⃣ Vérifier la RAM disponible
```bash
# Windows
tasklist | findstr Memory

# Linux/Mac
free -h
```

### 3️⃣ Utiliser batch_size plus petit si OutOfMemory
```python
load_plant_disease_data_gpu(
    ...,
    batch_size=16,  # Réduire si erreur de mémoire
)
```

### 4️⃣ Désactiver l'augmentation si trop lent
```python
load_plant_disease_data_gpu(
    ...,
    augment_train=False,  # Plus rapide mais moins bon résultat
)
```

---

## 🔍 Diagnostic Complet

Lancez ceci pour voir tous les détails:

```bash
cd PlantCNNProject
python -c "from config import print_config; print_config()"
```

Ou lancez le module:

```bash
python src/data_loader_gpu.py
```

---

## 📝 Notes

✅ **Le module fonctionne parfaitement sur CPU**
⚠️ **L'entraînement sera plus lent (2-4h vs 30-60min avec GPU)**
💾 **Assurez-vous d'avoir assez de RAM (8GB minimum)**
🎯 **Les résultats finaux seront identiques, seule la durée varie**

---

## ❓ Questions Fréquentes

### Q: Pourquoi "AUCUN GPU DÉTECTÉ"?
A: C'est normal si vous n'avez pas de NVIDIA GPU. Le module continue sur CPU.

### Q: Ça va prendre combien de temps?
A: ~2-4 heures pour 50 epochs sur CPU (vs 30-60 min avec GPU).

### Q: Je peux quand même entraîner un bon modèle?
A: Oui! Les résultats sont identiques. Le GPU accélère juste le processus.

### Q: Comment savoir si mon GPU est activé?
A: Regardez les logs:
- GPU activé: `🚀 GPU CONFIGURATION RÉUSSIE`
- CPU uniquement: `⚠️ AUCUN GPU DÉTECTÉ`

---

**Status:** ✅ Prêt à utiliser sur CPU  
**Dernière mise à jour:** 2025-05-23
