"""
Configuration globale du projet PlantDisease Detection
------------------------------------------------------
"""

import os
from pathlib import Path

# ============================================================================
# CHEMINS DE BASE
# ============================================================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'
LOGS_DIR = BASE_DIR / 'logs'
DOCS_DIR = BASE_DIR / 'docs'

# Sous-dossiers de données
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
TRAIN_DATA_DIR = PROCESSED_DATA_DIR / 'train'
VAL_DATA_DIR = PROCESSED_DATA_DIR / 'val'
TEST_DATA_DIR = PROCESSED_DATA_DIR / 'test'
SAMPLES_DIR = DATA_DIR / 'samples'

# Sous-dossiers de modèles
CHECKPOINT_DIR = MODEL_DIR / 'checkpoints'
TENSORBOARD_DIR = MODEL_DIR / 'logs'

# ============================================================================
# PARAMÈTRES DU MODÈLE
# ============================================================================

# Architecture
MODEL_CONFIG = {
    'architecture': 'MobileNetV2',  # ou 'custom_cnn'
    'input_shape': (224, 224, 3),
    'num_classes': None,  # Sera défini automatiquement
    'use_transfer_learning': True,
    'freeze_base_model': True,
    'fine_tune_at': 100,  # Nombre de couches à geler
}

# Entraînement
TRAINING_CONFIG = {
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.0001,
    'learning_rate_fine_tune': 0.00001,
    'validation_split': 0.2,
    'test_split': 0.1,
    'random_seed': 42,
    
    # Optimiseur
    'optimizer': 'adam',
    'loss': 'categorical_crossentropy',
    'metrics': ['accuracy', 'top_k_categorical_accuracy'],
    
    # Callbacks
    'early_stopping_patience': 10,
    'reduce_lr_patience': 5,
    'reduce_lr_factor': 0.5,
    'reduce_lr_min_lr': 1e-7,
}

# Data Augmentation
AUGMENTATION_CONFIG = {
    'enabled': True,
    'rotation_range': 20,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'horizontal_flip': True,
    'vertical_flip': False,
    'zoom_range': 0.2,
    'shear_range': 0.1,
    'fill_mode': 'nearest',
    'brightness_range': [0.8, 1.2],
}

# ============================================================================
# PARAMÈTRES DE PREPROCESSING
# ============================================================================

PREPROCESSING_CONFIG = {
    'img_size': (224, 224),
    'color_mode': 'rgb',
    'rescale': 1./255,
    'interpolation': 'bilinear',
    
    # Normalisation ImageNet
    'imagenet_mean': [0.485, 0.456, 0.406],
    'imagenet_std': [0.229, 0.224, 0.225],
}

# ============================================================================
# PARAMÈTRES D'ÉVALUATION
# ============================================================================

EVALUATION_CONFIG = {
    'batch_size': 32,
    'top_k_values': [1, 3, 5],
    'save_predictions': True,
    'save_confusion_matrix': True,
    'save_per_class_metrics': True,
    'num_error_examples': 10,
}

# ============================================================================
# PARAMÈTRES DE L'APPLICATION WEB
# ============================================================================

FLASK_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': True,
    'max_content_length': 16 * 1024 * 1024,  # 16MB
    'allowed_extensions': {'png', 'jpg', 'jpeg', 'gif'},
    'upload_folder': 'uploads',
}

# ============================================================================
# PARAMÈTRES D'EXPORT
# ============================================================================

EXPORT_CONFIG = {
    # TensorFlow Lite
    'tflite': {
        'enabled': True,
        'quantize': True,
        'optimize': True,
    },
    
    # ONNX
    'onnx': {
        'enabled': False,
        'opset_version': 13,
    },
    
    # TensorFlow.js
    'tfjs': {
        'enabled': False,
        'quantization_dtype': 'uint8',
    },
    
    # SavedModel
    'saved_model': {
        'enabled': True,
    }
}

# ============================================================================
# PARAMÈTRES DE LOGGING
# ============================================================================

LOGGING_CONFIG = {
    'level': 'INFO',  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': LOGS_DIR / 'app.log',
    'max_bytes': 10 * 1024 * 1024,  # 10MB
    'backup_count': 5,
}

# ============================================================================
# KAGGLE API
# ============================================================================

KAGGLE_CONFIG = {
    'dataset': 'emmarex/plantdisease',
    'download_path': RAW_DATA_DIR,
}

# ============================================================================
# METADATA
# ============================================================================

PROJECT_METADATA = {
    'name': 'PlantDisease Detection',
    'version': '1.0.0',
    'description': 'Détection automatique de maladies des plantes par deep learning',
    'author': 'Votre Nom',
    'email': 'votre.email@example.com',
    'license': 'MIT',
    'repository': 'https://github.com/votre-username/plant-disease-detection',
}

# ============================================================================
# CLASSES DE MALADIES (à mettre à jour après analyse du dataset)
# ============================================================================

PLANT_CATEGORIES = [
    'Apple',
    'Blueberry',
    'Cherry',
    'Corn',
    'Grape',
    'Orange',
    'Peach',
    'Pepper',
    'Potato',
    'Raspberry',
    'Soybean',
    'Squash',
    'Strawberry',
    'Tomato',
]

# ============================================================================
# INFORMATIONS SUR LES MALADIES (pour recommandations)
# ============================================================================

DISEASE_INFO = {
    'Apple___Apple_scab': {
        'severity': 'high',
        'description': 'Taches brunes ou noires sur les feuilles et fruits',
        'treatment': 'Fongicide, élimination des feuilles infectées',
    },
    'Apple___Black_rot': {
        'severity': 'high',
        'description': 'Pourriture noire des fruits',
        'treatment': 'Taille sanitaire, fongicide préventif',
    },
    'Tomato___Late_blight': {
        'severity': 'critical',
        'description': 'Mildiou, peut détruire toute la récolte',
        'treatment': 'Fongicide cuivré, élimination rapide des plants infectés',
    },
    'Tomato___Early_blight': {
        'severity': 'medium',
        'description': 'Taches brunes concentriques sur les feuilles',
        'treatment': 'Rotation des cultures, fongicide',
    },
    # Ajouter plus d'informations pour chaque maladie
}

# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def create_directories():
    """Crée tous les dossiers nécessaires"""
    directories = [
        DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
        TRAIN_DATA_DIR, VAL_DATA_DIR, TEST_DATA_DIR, SAMPLES_DIR,
        MODEL_DIR, CHECKPOINT_DIR, TENSORBOARD_DIR,
        LOGS_DIR, DOCS_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    
    print("✅ Tous les dossiers ont été créés")


def get_device():
    """Détecte le device disponible (CPU/GPU) et retourne ses infos"""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        cpus = tf.config.list_physical_devices('CPU')
        
        if gpus:
            return {
                'device': 'GPU',
                'gpu_count': len(gpus),
                'gpus': gpus,
                'cpus': cpus,
                'mixed_precision': tf.keras.mixed_precision.global_policy().name
            }
        else:
            return {
                'device': 'CPU',
                'gpu_count': 0,
                'gpus': None,
                'cpus': cpus,
                'mixed_precision': 'float32'
            }
    except ImportError:
        return {
            'device': 'CPU',
            'gpu_count': 0,
            'gpus': None,
            'cpus': None,
            'mixed_precision': 'float32'
        }


def print_config():
    """Affiche la configuration actuelle"""
    print("\n" + "="*60)
    print("🔧 CONFIGURATION DU PROJET")
    print("="*60)
    
    print(f"\n📁 Chemins:")
    print(f"  • Base: {BASE_DIR}")
    print(f"  • Données: {DATA_DIR}")
    print(f"  • Modèles: {MODEL_DIR}")
    
    print(f"\n🤖 Modèle:")
    print(f"  • Architecture: {MODEL_CONFIG['architecture']}")
    print(f"  • Taille entrée: {MODEL_CONFIG['input_shape']}")
    print(f"  • Transfer Learning: {MODEL_CONFIG['use_transfer_learning']}")
    
    print(f"\n📊 Entraînement:")
    print(f"  • Batch size: {TRAINING_CONFIG['batch_size']}")
    print(f"  • Époques: {TRAINING_CONFIG['epochs']}")
    print(f"  • Learning rate: {TRAINING_CONFIG['learning_rate']}")
    print(f"  • Augmentation: {AUGMENTATION_CONFIG['enabled']}")
    
    device_info = get_device()
    print(f"\n⚙️ Hardware:")
    print(f"  • Device: {device_info['device']}")
    print(f"  • GPUs: {device_info['gpu_count']}")
    print(f"  • Precision: {device_info['mixed_precision']}")
    
    if device_info['device'] == 'GPU':
        print(f"  ✅ GPU disponible - Entraînement accéléré")
    else:
        print(f"  ℹ️ CPU uniquement - Entraînement sur CPU (plus lent)")
    
    print("\n" + "="*60 + "\n")


if __name__ == '__main__':
    # Créer les dossiers
    create_directories()
    
    # Afficher la configuration
    print_config()
