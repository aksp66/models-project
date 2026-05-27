"""
Script de Test du Data Loader avec tf.data API
----------------------------------------------
Teste le module data_loader.py même sans dataset
"""

import sys
from pathlib import Path
import numpy as np

# Ajouter src au path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def test_data_loader_module():
    """Test 1 : Importer le module"""
    print("\n" + "="*60)
    print("🧪 TEST 1 : Import du module")
    print("="*60)
    
    try:
        from data_loader import DataLoader, load_plant_disease_data
        print("✅ Module data_loader importé avec succès")
        print(f"  • Classe DataLoader disponible")
        print(f"  • Fonction load_plant_disease_data disponible")
        return True
    except ImportError as e:
        print(f"❌ Erreur d'import: {e}")
        return False

def test_dataloader_class():
    """Test 2 : Vérifier la classe DataLoader"""
    print("\n" + "="*60)
    print("🧪 TEST 2 : Classe DataLoader")
    print("="*60)
    
    from data_loader import DataLoader
    
    # Vérifier les méthodes
    methods = [
        '_get_classes',
        '_get_image_paths',
        '_load_and_preprocess_image',
        '_augment_image',
        'create_dataset',
        'get_class_info',
        'save_class_indices'
    ]
    
    for method in methods:
        if hasattr(DataLoader, method):
            print(f"  ✅ Méthode '{method}' présente")
        else:
            print(f"  ❌ Méthode '{method}' manquante")
            return False
    
    print("✅ Toutes les méthodes sont présentes")
    return True

def test_with_dummy_data():
    """Test 3 : Tester avec données fictives"""
    print("\n" + "="*60)
    print("🧪 TEST 3 : Création de données fictives")
    print("="*60)
    
    import tempfile
    import shutil
    from PIL import Image
    from data_loader import DataLoader
    
    # Créer un dossier temporaire
    temp_dir = Path(tempfile.mkdtemp())
    
    try:
        # Créer des classes fictives
        classes = ['Apple_healthy', 'Apple_scab', 'Tomato_healthy']
        
        for class_name in classes:
            class_dir = temp_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            
            # Créer 10 images fictives par classe
            for i in range(10):
                img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                img = Image.fromarray(img_array)
                img.save(class_dir / f'image_{i}.jpg')
        
        print(f"✅ Données fictives créées dans {temp_dir}")
        print(f"  • {len(classes)} classes")
        print(f"  • 10 images par classe")
        
        # Tester le DataLoader
        print("\n🔧 Test du DataLoader...")
        loader = DataLoader(str(temp_dir), img_size=(224, 224), batch_size=4)
        
        # Vérifier les classes
        print(f"✅ Classes détectées: {loader.classes}")
        
        # Créer un dataset
        train_ds, val_ds = loader.create_dataset(
            augment=True,
            validation_split=0.2
        )
        
        print(f"✅ Datasets créés")
        
        # Tester un batch
        for images, labels in train_ds.take(1):
            print(f"✅ Batch shape: {images.shape}")
            print(f"✅ Labels shape: {labels.shape}")
            print(f"✅ Images range: [{images.numpy().min():.3f}, {images.numpy().max():.3f}]")
        
        # Nettoyer
        shutil.rmtree(temp_dir)
        print("✅ Test avec données fictives réussi")
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        shutil.rmtree(temp_dir, ignore_errors=True)
        return False

def test_augmentation_functions():
    """Test 4 : Tester les fonctions d'augmentation"""
    print("\n" + "="*60)
    print("🧪 TEST 4 : Fonctions d'augmentation")
    print("="*60)
    
    import tensorflow as tf
    from data_loader import DataLoader
    
    # Créer un DataLoader fictif
    loader = DataLoader.__new__(DataLoader)
    loader.img_size = (224, 224)
    
    # Créer une image fictive
    image = tf.random.uniform((224, 224, 3), 0, 1)
    label = 0
    
    try:
        # Tester l'augmentation
        aug_image, aug_label = loader._augment_image(image, label)
        
        print(f"✅ Image originale: {image.shape}")
        print(f"✅ Image augmentée: {aug_image.shape}")
        print(f"✅ Range après augmentation: [{aug_image.numpy().min():.3f}, {aug_image.numpy().max():.3f}]")
        
        # Vérifier que les valeurs sont dans [0, 1]
        assert aug_image.numpy().min() >= 0.0, "Valeur minimale < 0"
        assert aug_image.numpy().max() <= 1.0, "Valeur maximale > 1"
        
        print("✅ Test d'augmentation réussi")
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def test_with_real_data():
    """Test 5 : Tester avec dataset réel (si disponible)"""
    print("\n" + "="*60)
    print("🧪 TEST 5 : Test avec dataset réel")
    print("="*60)
    
    data_dir = Path('data/raw')
    
    if not data_dir.exists():
        print("⚠️ Dataset réel non disponible (normal si pas encore téléchargé)")
        print(f"  Dossier recherché: {data_dir.absolute()}")
        print("\n📥 Pour télécharger le dataset:")
        print("  kaggle datasets download -d emmarex/plantdisease -p data/raw --unzip")
        return None
    
    try:
        from data_loader import load_plant_disease_data
        
        train_ds, val_ds, class_info = load_plant_disease_data(
            data_dir=str(data_dir),
            img_size=(224, 224),
            batch_size=32,
            validation_split=0.2,
            augment_train=True,
            seed=42
        )
        
        print(f"✅ Dataset réel chargé avec succès")
        print(f"  • Classes: {class_info['num_classes']}")
        print(f"  • Total images: {class_info['total_images']}")
        
        # Tester un batch
        for images, labels in train_ds.take(1):
            print(f"✅ Batch shape: {images.shape}")
            break
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_all_tests():
    """Exécute tous les tests"""
    print("\n" + "="*70)
    print("🧪 SUITE DE TESTS - DATA LOADER (tf.data API)")
    print("="*70)
    
    results = {
        'Import module': test_data_loader_module(),
        'Classe DataLoader': test_dataloader_class(),
        'Données fictives': test_with_dummy_data(),
        'Augmentation': test_augmentation_functions(),
        'Dataset réel': test_with_real_data()
    }
    
    # Résumé
    print("\n" + "="*70)
    print("📊 RÉSUMÉ DES TESTS")
    print("="*70)
    
    for test_name, result in results.items():
        if result is True:
            status = "✅ RÉUSSI"
        elif result is False:
            status = "❌ ÉCHOUÉ"
        else:
            status = "⚠️ IGNORÉ"
        print(f"  {test_name:20s} : {status}")
    
    # Score
    passed = sum(1 for r in results.values() if r is True)
    failed = sum(1 for r in results.values() if r is False)
    skipped = sum(1 for r in results.values() if r is None)
    total = len([r for r in results.values() if r is not None])
    
    print(f"\n🎯 Score: {passed}/{total} tests réussis")
    if failed > 0:
        print(f"⚠️ {failed} test(s) échoué(s)")
    if skipped > 0:
        print(f"ℹ️ {skipped} test(s) ignoré(s)")
    
    print("\n" + "="*70)
    
    if passed == total and failed == 0:
        print("🎉 TOUS LES TESTS SONT RÉUSSIS !")
        print("✅ Le module data_loader.py fonctionne parfaitement")
    else:
        print("⚠️ Certains tests ont échoué")
        print("🔧 Vérifiez les erreurs ci-dessus")
    
    print("="*70 + "\n")

if __name__ == '__main__':
    run_all_tests()
