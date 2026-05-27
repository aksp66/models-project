# 🚀 Guide de Démarrage Rapide

Ce guide vous permettra de démarrer rapidement avec le projet de détection de maladies des plantes.

---

## ⚡ Installation Express (5 minutes)

### 1. Prérequis
- Python 3.8+
- pip
- 4GB RAM minimum

### 2. Installation

```bash
# Cloner le repository
git clone https://github.com/votre-username/plant-disease-detection.git
cd plant-disease-detection

# Créer l'environnement virtuel
python -m venv venv

# Activer l'environnement
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

### 3. Télécharger le Dataset

**Option A - Via Kaggle API (Recommandé)**
```bash
# Placer votre kaggle.json dans ~/.kaggle/
kaggle datasets download -d emmarex/plantdisease -p data/raw --unzip
```

**Option B - Téléchargement Manuel**
1. Allez sur https://www.kaggle.com/datasets/emmarex/plantdisease
2. Téléchargez et extrayez dans `data/raw/`

---

## 🎯 Utilisation Rapide

### Option 1 : Utiliser un Modèle Pré-entraîné (Rapide)

Si vous avez un modèle pré-entraîné :

```bash
# Placer le modèle dans models/best_model.h5
# Placer classes.json dans models/classes.json

# Lancer l'application web
python app.py
```

Accédez à **http://localhost:5000** et uploadez une image !

### Option 2 : Entraîner Votre Propre Modèle (2-4 heures)

```bash
# Lancer Jupyter
jupyter notebook notebooks/plant_disease_detection.ipynb

# Exécuter toutes les cellules
# Le modèle sera sauvegardé dans models/
```

---

## 📝 Exemples d'Utilisation

### 1. Prédiction en Ligne de Commande

```bash
# Prédiction simple
python predict.py path/to/image.jpg

# Mode verbeux avec top-10
python predict.py image.jpg --verbose --top-k 10

# Plusieurs images
python predict.py image1.jpg image2.jpg image3.jpg

# Sauvegarder les résultats
python predict.py image.jpg --output results.json
```

### 2. Application Web

```bash
python app.py
# Ouvrir http://localhost:5000
```

### 3. API REST

```bash
# Démarrer le serveur
python app.py

# Faire une requête
curl -X POST http://localhost:5000/predict \
  -F "file=@image.jpg"
```

### 4. Utilisation en Python

```python
from tensorflow import keras
import numpy as np
from PIL import Image
import json

# Charger le modèle
model = keras.models.load_model('models/best_model.h5')

# Charger les classes
with open('models/classes.json', 'r') as f:
    classes = json.load(f)

# Préparer l'image
img = Image.open('image.jpg').convert('RGB')
img = img.resize((224, 224))
img_array = np.array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Prédire
predictions = model.predict(img_array)
predicted_class = classes[np.argmax(predictions)]

print(f"Prédiction: {predicted_class}")
print(f"Confiance: {np.max(predictions)*100:.2f}%")
```

---

## 📊 Workflow Complet

```
1. Installation
   └─> pip install -r requirements.txt

2. Téléchargement Dataset
   └─> kaggle datasets download

3. Entraînement
   └─> jupyter notebook (2-4h)
       ├─> Exploration des données
       ├─> Préparation + Augmentation
       ├─> Construction du modèle
       ├─> Entraînement (50 époques)
       └─> Évaluation

4. Test
   └─> python predict.py image.jpg

5. Déploiement
   └─> python app.py (Web)
   └─> Docker (Production)
```

---

## 🔧 Configuration Personnalisée

### Modifier les Paramètres d'Entraînement

Éditez `config.py` :

```python
TRAINING_CONFIG = {
    'batch_size': 32,        # Augmenter si GPU puissant
    'epochs': 50,            # Plus d'époques = meilleur modèle
    'learning_rate': 0.0001, # Réduire si le modèle oscille
}

AUGMENTATION_CONFIG = {
    'rotation_range': 20,    # Augmenter pour plus de variations
    'zoom_range': 0.2,       # 0-1
}
```

### Changer l'Architecture

Dans le notebook ou `config.py` :

```python
MODEL_CONFIG = {
    'architecture': 'MobileNetV2',  # ou 'ResNet50', 'EfficientNetB0'
    'use_transfer_learning': True,  # False pour CNN from scratch
}
```

---

## 🎯 Points de Contrôle Rapides

### ✅ Installation Réussie
```bash
python -c "import tensorflow as tf; print(f'TF version: {tf.__version__}')"
# Devrait afficher: TF version: 2.15.0
```

### ✅ Dataset Correct
```bash
python -c "from pathlib import Path; print(f'Classes: {len(list(Path('data/raw').iterdir()))}')"
# Devrait afficher: Classes: 38
```

### ✅ Modèle Disponible
```bash
python -c "from pathlib import Path; print(f'Modèle: {Path('models/best_model.h5').exists()}')"
# Devrait afficher: Modèle: True
```

---

## 🐛 Résolution de Problèmes

### Problème : Erreur d'importation TensorFlow
```bash
# Réinstaller TensorFlow
pip uninstall tensorflow
pip install tensorflow==2.15.0
```

### Problème : Out of Memory pendant l'entraînement
```python
# Réduire le batch_size dans config.py
TRAINING_CONFIG['batch_size'] = 16  # Au lieu de 32
```

### Problème : Modèle introuvable
```bash
# Vérifier le chemin
ls -la models/
# Si vide, entraîner d'abord le modèle avec le notebook
```

### Problème : Dataset introuvable
```bash
# Vérifier la structure
tree data/raw -L 2
# Devrait montrer 38 dossiers de classes
```

---

## 📚 Ressources

### Documentation
- **README.md** : Documentation complète
- **notebooks/** : Notebooks Jupyter annotés
- **docs/** : Visualisations et graphiques

### Support
- GitHub Issues : Signaler des bugs
- Discussions : Poser des questions
- Email : votre.email@example.com

### Liens Utiles
- Dataset : https://www.kaggle.com/datasets/emmarex/plantdisease
- TensorFlow : https://www.tensorflow.org/
- Keras : https://keras.io/

---

## 🎓 Prochaines Étapes

Après avoir terminé ce guide :

1. **Explorer le Notebook** : Comprendre chaque étape de l'entraînement
2. **Tester l'Application** : Uploader vos propres images
3. **Améliorer le Modèle** : Expérimenter avec différentes architectures
4. **Déployer** : Mettre en production sur Heroku, AWS, ou GCP

---

## ⏱️ Temps Estimés

| Tâche | Temps |
|-------|-------|
| Installation | 5 min |
| Téléchargement Dataset | 10-20 min |
| Entraînement (CPU) | 2-4 heures |
| Entraînement (GPU) | 30-60 min |
| Test et Évaluation | 15 min |
| Déploiement Web | 5 min |

---

## ✅ Checklist de Démarrage

- [ ] Python 3.8+ installé
- [ ] Repository cloné
- [ ] Environnement virtuel créé et activé
- [ ] Dépendances installées
- [ ] Dataset téléchargé et extrait
- [ ] Notebook Jupyter fonctionnel
- [ ] Modèle entraîné et sauvegardé
- [ ] Application web testée
- [ ] Première prédiction réussie

---

**🌟 Vous êtes prêt ! Bon développement !** 🌿
