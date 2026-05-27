#!/usr/bin/env python
"""
Script de test du data_loader_gpu sur CPU
=========================================

Ce script teste le chargement des données avec data_loader_gpu.py
en mode CPU (sans GPU).

Usage:
    python test_data_loader_cpu.py
"""

import sys
import os
from pathlib import Path

# Ajouter src au path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import tensorflow as tf
from data_loader_gpu import configure_gpu, load_plant_disease_data_gpu


def main():
    print("\n" + "="*70)
    print("🧪 TEST DATA_LOADER_GPU - MODE CPU")
    print("="*70)
    
    # Configurer GPU (ou CPU si pas de GPU)
    print("\n1️⃣ Configuration GPU/CPU:")
    gpu_available = configure_gpu()
    
    # Configuration
    config = {
        'DATA_DIR': 'data/raw',
        'IMG_SIZE': (224, 224),
        'BATCH_SIZE': 32,  # Réduit pour CPU
        'VALIDATION_SPLIT': 0.2,
        'TEST_SPLIT': 0.1,
    }
    
    print("\n2️⃣ Vérification des données:")
    data_dir = Path(config['DATA_DIR'])
    
    if not data_dir.exists():
        print(f"❌ Dossier '{data_dir}' non trouvé!")
        print(f"   Créez la structure:")
        print(f"   data/")
        print(f"   └── raw/")
        print(f"       ├── Class1/")
        print(f"       │   ├── image1.jpg")
        print(f"       │   └── ...")
        print(f"       └── Class2/")
        print(f"           └── ...")
        return False
    
    classes = [d.name for d in data_dir.iterdir() if d.is_dir()]
    if not classes:
        print(f"❌ Aucun dossier de classe trouvé dans '{data_dir}'!")
        return False
    
    print(f"✅ Classes trouvées: {classes}")
    
    # Charger les données
    print("\n3️⃣ Chargement des données:")
    try:
        train_dataset, val_dataset, test_dataset, class_info = load_plant_disease_data_gpu(
            data_dir=config['DATA_DIR'],
            img_size=config['IMG_SIZE'],
            batch_size=config['BATCH_SIZE'],
            validation_split=config['VALIDATION_SPLIT'],
            test_split=config['TEST_SPLIT'],
            augment_train=True,
            use_cache=False,  # CPU: pas de cache pour économiser RAM
            seed=42
        )
        
        print("✅ Datasets créés avec succès!")
        
    except Exception as e:
        print(f"❌ Erreur lors du chargement: {e}")
        return False
    
    # Afficher les infos
    print("\n4️⃣ Informations du dataset:")
    print(f"  • Nombre de classes: {class_info['num_classes']}")
    print(f"  • Total d'images: {class_info['total_images']}")
    print(f"  • Classes: {class_info['classes']}")
    print(f"  • Batch size: {class_info['batch_size']}")
    
    # Tester un batch
    print("\n5️⃣ Test d'un batch:")
    try:
        for images, labels in train_dataset.take(1):
            print(f"  • Batch shape: {images.shape}")
            print(f"  • Batch labels shape: {labels.shape}")
            print(f"  • Image dtype: {images.dtype}")
            print(f"  • Image min/max: [{images.numpy().min():.2f}, {images.numpy().max():.2f}]")
            print(f"  ✅ Batch compatible avec TensorFlow!")
            
    except Exception as e:
        print(f"❌ Erreur lors du test du batch: {e}")
        return False
    
    # Infos device
    print("\n6️⃣ Infos Device:")
    gpus = tf.config.list_physical_devices('GPU')
    cpus = tf.config.list_physical_devices('CPU')
    print(f"  • GPUs: {len(gpus)}")
    print(f"  • CPUs: {len(cpus)}")
    
    if gpus:
        print(f"  • Mode: GPU ⚡")
        print(f"  • Temps estimé (50 epochs): 30-60 minutes")
    else:
        print(f"  • Mode: CPU 🖥️")
        print(f"  • Temps estimé (50 epochs): 2-4 heures")
    
    print("\n" + "="*70)
    print("✅ TOUS LES TESTS RÉUSSIS!")
    print("="*70)
    print("\n💡 Prochaines étapes:")
    print("  1. Lancer le notebook: plant_disease_detection_gpu_optimized.ipynb")
    print("  2. Les datasets sont prêts à être utilisés!")
    print("  3. Entraîner le modèle avec model.fit(train_dataset, ...)")
    print("")
    
    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
