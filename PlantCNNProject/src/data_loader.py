"""
Module de chargement des données avec tf.data API
===================================================
Fournit une implémentation moderne et efficace pour charger le dataset PlantDisease
en utilisant tf.data.Dataset au lieu de l'ancien ImageDataGenerator.
"""

import os
from pathlib import Path
from typing import Tuple, Dict, Any
import json
import numpy as np
import tensorflow as tf


class DataLoader:
    """Chargeur de données optimisé utilisant tf.data API"""
    
    def __init__(self, data_dir: str, img_size: Tuple[int, int] = (224, 224), 
                 batch_size: int = 32, seed: int = 42):
        """
        Initialise le chargeur de données
        
        Args:
            data_dir: Chemin vers le répertoire contenant les images classées par dossiers
            img_size: Taille cible (hauteur, largeur)
            batch_size: Nombre d'images par batch
            seed: Graine pour reproductibilité
        """
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.batch_size = batch_size
        self.seed = seed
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
        Applique des augmentations de données
        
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
    
    def create_dataset(self, augment: bool = True, validation_split: float = 0.0):
        """
        Crée un dataset tf.data.Dataset optimisé
        
        Args:
            augment: Appliquer l'augmentation de données
            validation_split: Proportion pour validation (0.0 = pas de split)
            
        Returns:
            Dataset ou tuple de (train_dataset, val_dataset)
        """
        image_paths, labels = self._get_image_paths()
        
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
        
        # Split train/val si nécessaire
        if validation_split > 0:
            total_samples = len(image_paths)
            val_samples = int(total_samples * validation_split)
            
            train_dataset = dataset.skip(val_samples)
            val_dataset = dataset.take(val_samples)
            
            # Prefetch et batch
            train_dataset = train_dataset.batch(self.batch_size)
            train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
            
            val_dataset = val_dataset.batch(self.batch_size)
            val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)
            
            print(f"✅ Dataset créé avec split")
            print(f"  • Train: {total_samples - val_samples} images ({(1-validation_split)*100:.0f}%)")
            print(f"  • Validation: {val_samples} images ({validation_split*100:.0f}%)")
            
            return train_dataset, val_dataset
        else:
            dataset = dataset.batch(self.batch_size)
            dataset = dataset.prefetch(tf.data.AUTOTUNE)
            
            print(f"✅ Dataset créé (total: {len(image_paths)} images)")
            
            return dataset
    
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


def load_plant_disease_data(
    data_dir: str,
    img_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    validation_split: float = 0.2,
    augment_train: bool = True,
    seed: int = 42
) -> Tuple[tf.data.Dataset, tf.data.Dataset, Dict]:
    """
    Fonction helper pour charger simplement les données PlantDisease
    
    Args:
        data_dir: Chemin vers le répertoire de données
        img_size: Taille des images (hauteur, largeur)
        batch_size: Taille des batchs
        validation_split: Proportion de validation
        augment_train: Appliquer l'augmentation aux données d'entraînement
        seed: Graine aléatoire
        
    Returns:
        Tuple de (train_dataset, val_dataset, class_info)
    """
    # Créer le chargeur
    loader = DataLoader(data_dir, img_size, batch_size, seed)
    
    # Créer les datasets
    train_dataset, val_dataset = loader.create_dataset(
        augment=augment_train,
        validation_split=validation_split
    )
    
    # Récupérer les infos
    class_info = loader.get_class_info()
    
    print(f"\n📊 Statistiques du dataset:")
    print(f"  • Nombre de classes: {class_info['num_classes']}")
    print(f"  • Total d'images: {class_info['total_images']}")
    print(f"  • Taille des batchs: {batch_size}")
    
    return train_dataset, val_dataset, class_info


if __name__ == '__main__':
    # Exemple d'utilisation
    DATA_DIR = Path(__file__).parent.parent / 'data' / 'raw'
    
    try:
        loader = DataLoader(DATA_DIR)
        info = loader.get_class_info()
        
        print("\n🌿 Informations du Dataset:")
        print(f"  • Classes: {info['classes']}")
        print(f"  • Nombre total d'images: {info['total_images']}")
        
        # Créer les datasets
        train_ds, val_ds = loader.create_dataset(augment=True, validation_split=0.2)
        
        print("\n✅ Datasets créés avec succès!")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
