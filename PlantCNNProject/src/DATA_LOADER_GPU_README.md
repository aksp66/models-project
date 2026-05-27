# DataLoaderGPU - Module de Chargement Optimisé pour GPU

## 📋 Vue d'ensemble

Le module `data_loader_gpu.py` fournit une implémentation moderne et optimisée pour charger le dataset PlantDisease en utilisant TensorFlow's `tf.data API` avec des optimisations spécifiques pour GPU.

## 🚀 Optimisations Principales

✅ **Split Train/Val/Test** (70% / 20% / 10%) - Gestion automatique de la répartition  
✅ **Cache mémoire** - Met en cache les données pour éviter de recharger les images  
✅ **Mixed Precision Training** - Accélération 2-3x plus rapide  
✅ **Batch size optimisé** pour GPU (64 par défaut vs 32 auparavant)  
✅ **Augmentation GPU-accelerated** - Toutes les opérations sur GPU  
✅ **Prefetch automation** - Utilise `tf.data.AUTOTUNE` pour optimisation automatique  

## 📦 Composants

### 1. Fonction `configure_gpu()`

Configure TensorFlow pour utilisation optimale du GPU:
- Activation de la croissance mémoire
- Activation de Mixed Precision (float16/float32)
- Détection et affichage des GPUs disponibles

```python
from data_loader_gpu import configure_gpu
configure_gpu()
```

### 2. Classe `DataLoaderGPU`

Chargeur de données principal avec contrôle fin des options.

```python
from data_loader_gpu import DataLoaderGPU

loader = DataLoaderGPU(
    data_dir='data/raw',
    img_size=(224, 224),
    batch_size=64,
    seed=42,
    use_cache=True
)

# Créer les datasets
train_ds, val_ds, test_ds = loader.create_datasets(
    augment_train=True,
    validation_split=0.2,
    test_split=0.1
)

# Récupérer les infos
class_info = loader.get_class_info()
print(f"Classes: {class_info['classes']}")
print(f"Total images: {class_info['total_images']}")
```

### 3. Fonction `load_plant_disease_data_gpu()`

Fonction helper simplifiée pour charger les données en une seule ligne.

```python
from data_loader_gpu import load_plant_disease_data_gpu

train_dataset, val_dataset, test_dataset, class_info = load_plant_disease_data_gpu(
    data_dir='data/raw',
    img_size=(224, 224),
    batch_size=64,
    validation_split=0.2,
    test_split=0.1,
    augment_train=True,
    use_cache=True,
    seed=42
)

# Utiliser les datasets avec le modèle
num_classes = class_info['num_classes']
class_names = class_info['classes']

model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=50
)

# Évaluer sur le test set
test_loss, test_accuracy = model.evaluate(test_dataset)
```

## 📊 Retour de `load_plant_disease_data_gpu()`

```python
train_dataset, val_dataset, test_dataset, class_info = load_plant_disease_data_gpu(...)

# train_dataset, val_dataset, test_dataset : tf.data.Dataset optimisés
# class_info : Dict contenant:
#   - 'num_classes': int - Nombre de classes
#   - 'classes': list - Noms des classes
#   - 'class_indices': dict - Mapping classe -> indice
#   - 'class_counts': dict - Nombre d'images par classe
#   - 'total_images': int - Total d'images
#   - 'img_size': tuple - Taille des images
#   - 'batch_size': int - Taille des batchs
```

## 🔧 Augmentations Supportées

- **Rotation** : 0°, 90°, 180°, 270° aléatoire
- **Flip horizontal** : Aléatoire
- **Brightness** : ±20%
- **Contrast** : 70%-130%
- **Saturation** : 70%-130%
- **Zoom** : Crop aléatoire entre 70-100% puis resize

Toutes les augmentations sont exécutées sur GPU pour performance maximale.

## 💾 Structure des Données Attendue

```
data/
└── raw/
    ├── class_1/
    │   ├── image1.jpg
    │   ├── image2.png
    │   └── ...
    ├── class_2/
    │   ├── image1.jpg
    │   └── ...
    └── class_n/
        └── ...
```

Extensions supportées: `.jpg`, `.jpeg`, `.png`, `.JPG`, `.PNG`

## 📈 Performance

**Comparaison avec l'ancien `data_loader.py`:**

| Aspect | Ancien | GPU-Optimisé |
|--------|--------|-------------|
| Split automatique | Non (2 datasets) | Oui (3 datasets) |
| Cache mémoire | Non | Oui |
| Mixed Precision | Non | Oui (2-3x rapide) |
| Batch size | 32 | 64 |
| Augmentations GPU | Non | Oui |

## 🔄 Migration depuis l'ancien `DataLoader`

**Ancien code:**
```python
from data_loader import load_plant_disease_data

train_ds, val_ds, class_info = load_plant_disease_data(
    data_dir='data/raw',
    batch_size=32,
    validation_split=0.2
)
```

**Nouveau code:**
```python
from data_loader_gpu import load_plant_disease_data_gpu

train_ds, val_ds, test_ds, class_info = load_plant_disease_data_gpu(
    data_dir='data/raw',
    batch_size=64,
    validation_split=0.2,
    test_split=0.1,
    use_cache=True  # Nouveau!
)
```

## ⚙️ Paramètres par Défaut

```python
img_size = (224, 224)          # Taille MobileNetV2
batch_size = 64                # Optimisé GPU
validation_split = 0.2         # 20% validation
test_split = 0.1               # 10% test (nouveau!)
augment_train = True           # Augmenter train set
use_cache = True               # Cache en mémoire (nouveau!)
seed = 42                      # Reproductibilité
```

## 🐛 Dépannage

### "Aucun GPU détecté"
- Vérifier l'installation de CUDA et cuDNN
- Vérifier que TensorFlow GPU est installé : `pip install tensorflow[and-cuda]`

### "OutOfMemory" avec cache=True
- Réduire `batch_size`
- Désactiver le cache : `use_cache=False`

### Images non trouvées
- Vérifier que les images sont dans des sous-dossiers (un par classe)
- Vérifier les extensions supportées

## 📝 Exemple Complet

```python
import tensorflow as tf
from pathlib import Path
from data_loader_gpu import configure_gpu, load_plant_disease_data_gpu

# Configuration
configure_gpu()

CONFIG = {
    'IMG_SIZE': (224, 224),
    'BATCH_SIZE': 64,
    'VALIDATION_SPLIT': 0.2,
    'TEST_SPLIT': 0.1,
    'DATA_DIR': 'data/raw',
}

# Charger les données
train_ds, val_ds, test_ds, class_info = load_plant_disease_data_gpu(
    data_dir=CONFIG['DATA_DIR'],
    img_size=CONFIG['IMG_SIZE'],
    batch_size=CONFIG['BATCH_SIZE'],
    validation_split=CONFIG['VALIDATION_SPLIT'],
    test_split=CONFIG['TEST_SPLIT'],
    augment_train=True,
    use_cache=True,
)

# Utiliser avec le modèle
num_classes = class_info['num_classes']

model = tf.keras.Sequential([
    # Votre architecture ici
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50
)

# Évaluation finale
test_loss, test_accuracy = model.evaluate(test_ds)
print(f"Test Accuracy: {test_accuracy:.4f}")
```

## ✅ Utilisation dans le Notebook

Le notebook `plant_disease_detection_gpu_optimized.ipynb` utilise automatiquement ce module:

```python
from data_loader_gpu import DataLoaderGPU, configure_gpu, load_plant_disease_data_gpu

train_dataset, val_dataset, test_dataset, class_info = load_plant_disease_data_gpu(
    data_dir=CONFIG['DATA_DIR'],
    img_size=CONFIG['IMG_SIZE'],
    batch_size=CONFIG['BATCH_SIZE'],
    validation_split=CONFIG['VALIDATION_SPLIT'],
    test_split=CONFIG['TEST_SPLIT'],
    augment_train=CONFIG['AUGMENTATION'],
    use_cache=CONFIG['USE_CACHE'],
    seed=SEED
)
```

---

**Créé pour:** `plant_disease_detection_gpu_optimized.ipynb`  
**Date:** 2025  
**Compatible avec:** TensorFlow 2.x, Python 3.8+
