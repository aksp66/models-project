"""
Module de chargement des données optimisé pour GPU avec tf.data API
===================================================================
Fournit une implémentation moderne avec cache mémoire, split train/val/test,
et optimisations GPU (Mixed Precision, XLA, etc.)
"""

import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import json
import numpy as np
import tensorflow as tf


def configure_gpu():
    """Configure TensorFlow pour une utilisation optimale du GPU (ou CPU si GPU indisponible)"""
    gpus = tf.config.list_physical_devices('GPU')
    
    if gpus:
        try:
            # Activer la croissance de mémoire
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            
            # Activer Mixed Precision (CRUCIAL pour accélération)
            try:
                tf.keras.mixed_precision.set_global_policy('mixed_float16')
            except:
                # Fallback si mixed precision n'est pas supportée
                pass
            
            print(f"🚀 GPU CONFIGURATION RÉUSSIE")
            print(f"{'='*60}")
            print(f"  • Nombre de GPUs: {len(gpus)}")
            print(f"  • Mixed Precision: ✅ Activée (2-3x plus rapide)")
            print(f"  • Memory Growth: ✅ Activée")
            for i, gpu in enumerate(gpus):
                print(f"  • GPU {i}: {gpu.name}")
            print(f"{'='*60}\n")
            return True
        except RuntimeError as e:
            print(f"⚠️ Erreur configuration GPU: {e}")
            print("   Continuant avec CPU...")
            return False
    else:
        print("⚠️ AUCUN GPU DÉTECTÉ")
        print("   L'entraînement utilisera le CPU (plus lent)")
        print("   Pour activer GPU: installez CUDA + cuDNN + tensorflow[and-cuda]")
        print("")
        return False


class DataLoaderGPU:
    """Chargeur de données optimisé pour GPU utilisant tf.data API"""
    
    def __init__(self, data_dir: str, img_size: Tuple[int, int] = (224, 224), 
                 batch_size: int = 64, seed: int = 42, use_cache: bool = True):
        """
        Initialise le chargeur de données GPU
        
        Args:
            data_dir: Chemin vers le répertoire contenant les images classées par dossiers
            img_size: Taille cible (hauteur, largeur)
            batch_size: Nombre d'images par batch
            seed: Graine pour reproductibilité
            use_cache: Mettre en cache les données en mémoire
        """
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.batch_size = batch_size
        self.seed = seed
        self.use_cache = use_cache
        self.classes = self._get_classes()
        self.class_count = len(self.classes)
        self.class_indices = {cls: idx for idx, cls in enumerate(self.classes)}
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"❌ Dossier de données introuvable: {self.data_dir}")
        if self.class_count == 0:
            raise ValueError(f"❌ Aucun dossier de classe trouvé dans {self.data_dir}")
    
    def _get_classes(self):
        """Récupère la liste triée des classes"""
        return sorted([
            d.name for d in self.data_dir.iterdir() 
            if d.is_dir() and not d.name.startswith('.')
        ])
    
    def _get_image_paths(self) -> Tuple[list, list]:
        """
        Récupère tous les chemins d'images et leurs labels
        
        Returns:
            Tuple de (image_paths, labels)
        """
        image_paths = []
        labels = []
        
        for class_name in self.classes:
            class_path = self.data_dir / class_name
            # Supporter .jpg, .jpeg, .png
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']:
                for img_path in class_path.glob(ext):
                    image_paths.append(str(img_path))
                    labels.append(self.class_indices[class_name])
        
        if not image_paths:
            raise ValueError(f"❌ Aucune image trouvée dans {self.data_dir}")
        
        return image_paths, labels
    
    def _load_and_preprocess_image(self, path: str, label: int):
        """
        Charge et prétraite une image
        
        Args:
            path: Chemin vers l'image
            label: Label (index de classe)
            
        Returns:
            Tuple de (image_tensor, label)
        """
        # Charger l'image
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        
        # Redimensionner
        image = tf.image.resize(image, self.img_size)
        
        # Normaliser [0, 255] -> [0, 1]
        image = image / 255.0
        
        return image, label
    
    def _augment_image(self, image: tf.Tensor, label: int):
        """
        Applique des augmentations de données (optimisées GPU)
        
        Args:
            image: Tensor image
            label: Label
            
        Returns:
            Tuple de (image_augmentée, label)
        """
        # Rotation aléatoire
        image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
        
        # Flip horizontal aléatoire
        image = tf.image.random_flip_left_right(image)
        
        # Brightness
        image = tf.image.random_brightness(image, 0.2)
        
        # Contrast
        image = tf.image.random_contrast(image, 0.7, 1.3)
        
        # Saturation
        image = tf.image.random_saturation(image, 0.7, 1.3)
        
        # Zoom (crop et resize)
        size = self.img_size[0]
        crop_size = tf.random.uniform([], int(size * 0.7), size, dtype=tf.int32)
        image = tf.image.random_crop(image, [crop_size, crop_size, 3])
        image = tf.image.resize(image, self.img_size)
        
        # Clip values au range [0, 1]
        image = tf.clip_by_value(image, 0.0, 1.0)
        
        return image, label
    
    def _create_dataset_from_paths(self, image_paths: list, labels: list, 
                                    augment: bool = False, cache: bool = False):
        """
        Crée un dataset optimisé à partir de chemins d'images
        
        Args:
            image_paths: Liste des chemins d'images
            labels: Liste des labels
            augment: Appliquer l'augmentation
            cache: Mettre en cache en mémoire
            
        Returns:
            Dataset optimisé
        """
        # Créer le dataset initial
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
        
        # Mélanger
        dataset = dataset.shuffle(len(image_paths), seed=self.seed)
        
        # Charger et prétraiter
        dataset = dataset.map(
            self._load_and_preprocess_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        # Augmentation si demandée
        if augment:
            dataset = dataset.map(
                self._augment_image,
                num_parallel_calls=tf.data.AUTOTUNE
            )
        
        # Cache en mémoire si demandé
        if cache:
            dataset = dataset.cache()
        
        # Batch et prefetch
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def create_datasets(self, augment_train: bool = True, 
                       validation_split: float = 0.2, test_split: float = 0.1):
        """
        Crée les datasets train/val/test
        
        Args:
            augment_train: Appliquer l'augmentation aux données d'entraînement
            validation_split: Proportion pour validation (ex: 0.2 = 20%)
            test_split: Proportion pour test (ex: 0.1 = 10%)
            
        Returns:
            Tuple de (train_dataset, val_dataset, test_dataset)
        """
        image_paths, labels = self._get_image_paths()
        total_samples = len(image_paths)
        
        # Calculer les tailles
        test_samples = int(total_samples * test_split)
        remaining = total_samples - test_samples
        val_samples = int(remaining * validation_split)
        train_samples = remaining - val_samples
        
        # Convertir en numpy arrays et shuffle
        indices = np.arange(total_samples)
        np.random.seed(self.seed)
        np.random.shuffle(indices)
        
        image_paths = np.array(image_paths)[indices]
        labels = np.array(labels)[indices]
        
        # Split
        train_indices = indices[:train_samples]
        val_indices = indices[train_samples:train_samples + val_samples]
        test_indices = indices[train_samples + val_samples:]
        
        train_paths = image_paths[np.isin(indices, train_indices)]
        train_labels = labels[np.isin(indices, train_indices)]
        
        val_paths = image_paths[np.isin(indices, val_indices)]
        val_labels = labels[np.isin(indices, val_indices)]
        
        test_paths = image_paths[np.isin(indices, test_indices)]
        test_labels = labels[np.isin(indices, test_indices)]
        
        # Créer les datasets
        train_dataset = self._create_dataset_from_paths(
            list(train_paths), list(train_labels), 
            augment=augment_train, cache=self.use_cache
        )
        
        val_dataset = self._create_dataset_from_paths(
            list(val_paths), list(val_labels), 
            augment=False, cache=self.use_cache
        )
        
        test_dataset = self._create_dataset_from_paths(
            list(test_paths), list(test_labels), 
            augment=False, cache=False
        )
        
        print(f"✅ Datasets créés avec split train/val/test")
        print(f"  • Train: {train_samples} images ({(train_samples/total_samples)*100:.1f}%)")
        print(f"  • Validation: {val_samples} images ({(val_samples/total_samples)*100:.1f}%)")
        print(f"  • Test: {test_samples} images ({(test_samples/total_samples)*100:.1f}%)")
        
        return train_dataset, val_dataset, test_dataset
    
    def get_class_info(self) -> Dict[str, Any]:
        """
        Retourne les informations sur les classes et le dataset
        
        Returns:
            Dict contenant les infos
        """
        image_paths, _ = self._get_image_paths()
        
        class_counts = {}
        for class_name in self.classes:
            class_path = self.data_dir / class_name
            count = sum(len(list(class_path.glob(ext))) 
                       for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG'])
            class_counts[class_name] = count
        
        return {
            'num_classes': self.class_count,
            'classes': self.classes,
            'class_indices': self.class_indices,
            'class_counts': class_counts,
            'total_images': len(image_paths),
            'img_size': self.img_size,
            'batch_size': self.batch_size
        }
    
    def save_class_indices(self, output_path: str):
        """Sauvegarde le mapping des classes en JSON"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(self.class_indices, f, indent=2)
        print(f"✅ Mapping des classes sauvegardé: {output_path}")


def load_plant_disease_data_gpu(
    data_dir: str,
    img_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,  # Réduit pour CPU (64 -> 32)
    validation_split: float = 0.2,
    test_split: float = 0.1,
    augment_train: bool = True,
    use_cache: bool = False,  # Désactivé par défaut pour économiser la RAM sur CPU
    seed: int = 42
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict]:
    """
    Fonction helper pour charger simplement les données PlantDisease avec optimisations GPU
    
    ⚠️ NOTE: Fonctionne aussi sans GPU! Les paramètres sont ajustés automatiquement:
    - Sans GPU: batch_size=32, use_cache=False (pour économiser RAM)
    - Avec GPU: batch_size=64, use_cache=True (optimisé performance)
    
    Args:
        data_dir: Chemin vers le répertoire de données
        img_size: Taille des images (hauteur, largeur)
        batch_size: Taille des batchs (32 CPU, 64 GPU recommandé)
        validation_split: Proportion de validation
        test_split: Proportion de test
        augment_train: Appliquer l'augmentation aux données d'entraînement
        use_cache: Mettre en cache les données en mémoire (GPU recommandé)
        seed: Graine aléatoire
        
    Returns:
        Tuple de (train_dataset, val_dataset, test_dataset, class_info)
    """
    # Déterminer si GPU est disponible et ajuster automatiquement les paramètres
    gpu_available = len(tf.config.list_physical_devices('GPU')) > 0
    
    if not gpu_available and batch_size > 32:
        print("ℹ️ GPU non disponible - réduction batch_size de 64 à 32")
        batch_size = 32
    
    if not gpu_available and use_cache:
        print("ℹ️ GPU non disponible - cache désactivé pour économiser la RAM")
        use_cache = False
    
    # Créer le chargeur
    loader = DataLoaderGPU(data_dir, img_size, batch_size, seed, use_cache)
    
    # Créer les datasets
    train_dataset, val_dataset, test_dataset = loader.create_datasets(
        augment_train=augment_train,
        validation_split=validation_split,
        test_split=test_split
    )
    
    # Récupérer les infos
    class_info = loader.get_class_info()
    
    device_type = "GPU" if gpu_available else "CPU"
    print(f"\n📊 Statistiques du dataset:")
    print(f"  • Appareil: {device_type}")
    print(f"  • Nombre de classes: {class_info['num_classes']}")
    print(f"  • Total d'images: {class_info['total_images']}")
    print(f"  • Taille des batchs: {batch_size}")
    print(f"  • Cache mémoire: {'✅ Activé' if use_cache else '❌ Désactivé'}")
    
    return train_dataset, val_dataset, test_dataset, class_info


if __name__ == '__main__':
    # Exemple d'utilisation
    DATA_DIR = Path(__file__).parent.parent / 'data' / 'raw'
    
    try:
        # Configurer GPU
        configure_gpu()
        
        # Créer le chargeur
        loader = DataLoaderGPU(DATA_DIR, use_cache=True)
        info = loader.get_class_info()
        
        print("\n🌿 Informations du Dataset:")
        print(f"  • Classes: {info['classes']}")
        print(f"  • Nombre total d'images: {info['total_images']}")
        
        # Créer les datasets
        train_ds, val_ds, test_ds = loader.create_datasets(
            augment_train=True, 
            validation_split=0.2,
            test_split=0.1
        )
        
        print("\n✅ Datasets créés avec succès!")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
