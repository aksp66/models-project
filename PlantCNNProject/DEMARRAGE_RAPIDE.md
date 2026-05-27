# ⚡ Démarrage Rapide - Data Loader GPU/CPU

## 🚀 En 3 Étapes

### 1️⃣ Préparer les données (5 min)
```
Créer la structure:

data/
└── raw/
    ├── Apple/
    │   ├── apple_1.jpg
    │   ├── apple_2.jpg
    │   └── ...
    ├── Tomato/
    │   ├── tomato_1.jpg
    │   └── ...
    └── ...autres classes...
```

### 2️⃣ Tester le module (2 min)
```bash
cd PlantCNNProject
python test_data_loader_cpu.py
```

Résultat attendu:
```
✅ TOUS LES TESTS RÉUSSIS!
```

### 3️⃣ Utiliser dans votre code
```python
from src.data_loader_gpu import load_plant_disease_data_gpu

# Une seule ligne pour charger tout!
train_ds, val_ds, test_ds, class_info = load_plant_disease_data_gpu(
    data_dir='data/raw'
)

# Utiliser directement
model.fit(train_ds, validation_data=val_ds, epochs=50)
```

**Total:** ~5 minutes pour être opérationnel! ✅

---

## 📊 Status Automatique

Le module **détecte automatiquement** votre device:

✅ **GPU disponible?** → Utilise GPU avec cache + batch_size=64  
✅ **Pas de GPU?** → Utilise CPU avec batch_size=32  

**Aucune configuration manuelle requise!**

---

## 🎯 Intégration Notebook

Pour utiliser dans le notebook `plant_disease_detection_gpu_optimized.ipynb`:

```python
# Le notebook s'attend à ce code:
from data_loader_gpu import load_plant_disease_data_gpu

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

# Utiliser les datasets
model.fit(train_dataset, validation_data=val_dataset, epochs=50)
test_loss, test_acc = model.evaluate(test_dataset)
```

---

## ⏱️ Temps Estimé

```
GPU (Optionnel)        CPU (Actuellement)
──────────────         ──────────────
< 1 min charge         1-2 min charge
30-60 min training     2-4 heures training
──────────────         ──────────────
30-60 minutes          2-4 heures TOTAL
```

---

## 📁 Fichiers Clés

```
src/
├── data_loader_gpu.py              ← Module principal
└── DATA_LOADER_GPU_README.md       ← Doc détaillée

README_NOUVEAU_DATALOADER.md        ← Vue d'ensemble
GPU_CPU_STATUS.md                   ← Status actuel
SOLUTION_GPU_NON_DISPONIBLE.md      ← Si pas de GPU
test_data_loader_cpu.py             ← Script de test
```

---

## ✨ Features

- ✅ Split automatique train/val/test (70/20/10)
- ✅ Augmentation d'images
- ✅ Cache mémoire (GPU)
- ✅ Auto-détection device
- ✅ Normalisation images
- ✅ Batch optimisé
- ✅ Compatible TensorFlow

---

## ❓ Questions Fréquentes

**Q: Pas de GPU, ça va marcher?**  
A: Oui! Fonctionne sur CPU (2-4h vs 30-60min avec GPU)

**Q: Comment activer le GPU?**  
A: Voir `GPU_SETUP_GUIDE.md`

**Q: Mes données ne chargent pas?**  
A: Vérifier la structure `data/raw/ClassName/image.jpg`

**Q: Erreur de mémoire?**  
A: Réduire `batch_size` dans `load_plant_disease_data_gpu(batch_size=16)`

---

## 🧪 Test Complet

```bash
# Tout tester d'un coup
python test_data_loader_cpu.py
```

Affiche:
- Status GPU/CPU
- Classes trouvées
- Nombre d'images
- Format des données
- Compatibilité TensorFlow

---

## 🎓 Exemple Complet

```python
import tensorflow as tf
from src.data_loader_gpu import load_plant_disease_data_gpu

# Charger
train_ds, val_ds, test_ds, class_info = load_plant_disease_data_gpu(
    data_dir='data/raw',
    batch_size=32,
    augment_train=True
)

# Infos
print(f"Classes: {class_info['classes']}")
print(f"Total images: {class_info['total_images']}")

# Modèle
model = tf.keras.Sequential([...])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

# Entraînement
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50
)

# Évaluation
results = model.evaluate(test_ds)
```

---

## 🎯 Prochaines Étapes

1. Créer `data/raw/` avec vos images
2. Lancer `python test_data_loader_cpu.py`
3. Utiliser le module dans votre code
4. Entraîner le modèle
5. (Optionnel) Installer GPU pour accélérer

---

## 💡 Tips

- **Tester d'abord**: `python test_data_loader_cpu.py` avant entraînement
- **Augmentation**: Toujours à True pour meilleur résultat
- **Cache**: Activé auto pour GPU, désactivé pour CPU
- **Batch size**: Ajusté auto selon device

---

## ✅ Checklist

- [ ] `data/raw/` créé avec images
- [ ] `test_data_loader_cpu.py` réussi
- [ ] Module importé dans votre code
- [ ] Modèle créé et compilé
- [ ] `model.fit(train_ds, ...)` lancé

Vous êtes prêt! 🚀

---

**Créé:** 2025-05-23  
**Status:** ✅ Prêt à l'emploi
