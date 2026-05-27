# 🚀 Guide Configuration GPU - Dépannage

## ❌ Erreur: "AUCUN GPU DÉTECTÉ"

Vous avez reçu ce message:
```
⚠️ AUCUN GPU DÉTECTÉ
   L'entraînement utilisera le CPU (plus lent)
   Pour activer GPU: installez CUDA + cuDNN + tensorflow[and-cuda]
```

**C'est normal!** Le module `data_loader_gpu.py` est conçu pour fonctionner **avec ou sans GPU**. Continuez avec CPU!

---

## ✅ Solutions

### Solution 1: Utiliser CPU (Plus simple)

Le module s'ajuste automatiquement:
- ✅ **batch_size**: Réduit de 64 → 32 (moins de RAM)
- ✅ **cache**: Désactivé (économise la RAM)
- ✅ Tout fonctionne normalement, juste plus lent

**Aucune action requise!** Continuez d'utiliser le notebook normalement.

**Temps estimé pour 50 epochs:**
- CPU: 2-4 heures
- GPU: 30-60 minutes

### Solution 2: Installer le GPU (Optionnel, plus rapide)

Si vous voulez accélérer l'entraînement:

#### Prérequis Windows:
1. **NVIDIA GPU** (RTX/GTX série, pas intégré)
2. **Drivers NVIDIA** à jour
3. **CUDA 11.8+** ([nvidia.com/cuda](https://developer.nvidia.com/cuda-downloads))
4. **cuDNN 8.x** ([nvidia.com/cudnn](https://developer.nvidia.com/cudnn))

#### Installation TensorFlow GPU:

```bash
# Désinstaller version CPU
pip uninstall tensorflow -y

# Installer version GPU
pip install tensorflow[and-cuda]

# Ou spécifiquement
pip install tensorflow-gpu==2.15
```

#### Vérifier l'installation:

```bash
python -c "
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
print(f'GPUs détectés: {len(gpus)}')
for gpu in gpus:
    print(f'  - {gpu.name}')
"
```

**Résultat attendu:**
```
GPUs détectés: 1
  - /physical_device:GPU:0
```

---

## 📊 Comparaison Performance

| Aspect | CPU | GPU |
|--------|-----|-----|
| **Temps/epoch** | 2-4 min | 30-60 sec |
| **50 epochs** | 2-4h | 30-60 min |
| **Batch size** | 32 | 64 |
| **Cache** | Désactivé | Activé |
| **Installation** | Déjà incluse | ~2-3h setup |

---

## 🎯 Status Actuel

Votre configuration utilise **CPU** avec les ajustements automatiques:

```python
# Avant (GPU)
batch_size=64, use_cache=True

# Maintenant (CPU) - Ajusté automatiquement
batch_size=32, use_cache=False
```

**Les résultats du modèle sont identiques!** Seule la vitesse varie.

---

## 💡 Conseils pour Optimiser CPU

### 1. Réduire les epochs si vous testez
```python
model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=5  # Au lieu de 50 pour tester
)
```

### 2. Augmenter batch_size si vous avez assez de RAM
```python
load_plant_disease_data_gpu(
    ...,
    batch_size=64  # Augmenter si RAM libre > 8GB
)
```

### 3. Utiliser un modèle plus léger
```python
# Au lieu de MobileNetV2 (3.5M params)
# Utiliser MobileNet (4.2M) ou EfficientNetB0 (5.3M)
```

### 4. Paralléliser les opérations
```python
# Réactiver le cache pour CPU haute performance
load_plant_disease_data_gpu(
    ...,
    use_cache=True,  # Si RAM > 16GB
    batch_size=64    # Si RAM > 16GB
)
```

---

## 🔧 Dépannage Avancé

### Problème: "OutOfMemory" avec CPU

**Solution:**
```python
load_plant_disease_data_gpu(
    ...,
    batch_size=16,      # Réduire davantage
    use_cache=False     # Déjà désactivé par défaut
)
```

### Problème: Entraînement très lent

C'est normal sur CPU! Vérifications:
1. Les autres processus consomment-ils la CPU?
2. Pouvez-vous basculer vers GPU? (Voir Solution 2)
3. Réduire `augment_train=False` pour accélérer le preprocessing

### Problème: Après installation GPU, toujours pas détecté

```bash
# Vérifier les variables d'environnement
echo %CUDA_PATH%
echo %CUDNN_PATH%

# Réinstaller tensorflow
pip install --upgrade --force-reinstall tensorflow[and-cuda]==2.15
```

---

## 📝 Code pour Vérifier Votre Configuration

```python
import tensorflow as tf
from data_loader_gpu import configure_gpu

# Configurer et afficher le status
configure_gpu()

# Vérifier
gpus = tf.config.list_physical_devices('GPU')
cpus = tf.config.list_physical_devices('CPU')

print(f"\n📊 Configuration TensorFlow:")
print(f"  • TensorFlow version: {tf.__version__}")
print(f"  • GPUs: {len(gpus)}")
print(f"  • CPUs: {len(cpus)}")
print(f"  • Mixed Precision: {tf.keras.mixed_precision.global_policy().name}")
```

---

## ✨ Résumé

| Situation | Action | Résultat |
|-----------|--------|----------|
| **GPU indisponible** | Aucune - utiliser CPU | Fonctionne normalement, 2-4h |
| **GPU disponible** | Installer CUDA + cuDNN | Fonctionne 3-5x plus rapide |
| **Pas sûr du status** | Lancer le code ci-dessus | Vérification automatique |

**Recommandation:** Démarrez avec CPU maintenant, passez à GPU plus tard si besoin.

---

**Questions?** Vérifiez les logs d'erreur dans le notebook ou lancez:
```bash
python src/data_loader_gpu.py
```
