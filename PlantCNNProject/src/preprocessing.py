"""
Utilitaires pour le prétraitement et la manipulation des données
----------------------------------------------------------------
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import json
import shutil
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from tqdm import tqdm

class DataPreprocessor:
    """Classe pour prétraiter le dataset PlantDisease"""
    
    def __init__(self, data_dir, output_dir=None):
        """
        Initialise le preprocessor
        
        Args:
            data_dir: Dossier contenant les données brutes
            output_dir: Dossier pour sauvegarder les données prétraitées
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir) if output_dir else self.data_dir.parent / 'processed'
        self.classes = []
        self.class_counts = {}
        
    def analyze_dataset(self):
        """Analyse le dataset et retourne des statistiques"""
        print("📊 Analyse du dataset en cours...")
        
        # Lister toutes les classes
        self.classes = sorted([d.name for d in self.data_dir.iterdir() if d.is_dir()])
        
        # Compter les images par classe
        for class_name in tqdm(self.classes, desc="Comptage des images"):
            class_path = self.data_dir / class_name
            num_images = len(list(class_path.glob('*.jpg'))) + \
                        len(list(class_path.glob('*.png'))) + \
                        len(list(class_path.glob('*.JPG')))
            self.class_counts[class_name] = num_images
        
        # Statistiques
        total_images = sum(self.class_counts.values())
        avg_images = np.mean(list(self.class_counts.values()))
        std_images = np.std(list(self.class_counts.values()))
        
        stats = {
            'num_classes': len(self.classes),
            'total_images': total_images,
            'avg_images_per_class': avg_images,
            'std_images_per_class': std_images,
            'min_images': min(self.class_counts.values()),
            'max_images': max(self.class_counts.values()),
            'classes': self.classes,
            'class_counts': self.class_counts
        }
        
        print(f"\n✅ Analyse terminée:")
        print(f"  • Nombre de classes: {stats['num_classes']}")
        print(f"  • Total d'images: {stats['total_images']}")
        print(f"  • Moyenne par classe: {stats['avg_images_per_class']:.0f} ± {stats['std_images_per_class']:.0f}")
        print(f"  • Min/Max: {stats['min_images']} / {stats['max_images']}")
        
        return stats
    
    def check_image_integrity(self):
        """Vérifie l'intégrité de toutes les images"""
        print("\n🔍 Vérification de l'intégrité des images...")
        
        corrupted = []
        
        for class_name in tqdm(self.classes, desc="Vérification"):
            class_path = self.data_dir / class_name
            
            for img_path in class_path.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    try:
                        img = Image.open(img_path)
                        img.verify()
                    except Exception as e:
                        corrupted.append({
                            'path': str(img_path),
                            'error': str(e)
                        })
        
        if corrupted:
            print(f"\n⚠️ {len(corrupted)} images corrompues détectées:")
            for item in corrupted[:5]:
                print(f"  • {item['path']}: {item['error']}")
            
            # Sauvegarder la liste complète
            df = pd.DataFrame(corrupted)
            df.to_csv(self.output_dir / 'corrupted_images.csv', index=False)
        else:
            print("\n✅ Toutes les images sont valides!")
        
        return corrupted
    
    def visualize_class_distribution(self, save_path=None):
        """Visualise la distribution des classes"""
        fig, axes = plt.subplots(1, 2, figsize=(20, 6))
        
        # Bar chart
        sorted_classes = sorted(self.class_counts.items(), key=lambda x: x[1], reverse=True)
        classes_names = [c[0] for c in sorted_classes]
        classes_values = [c[1] for c in sorted_classes]
        
        axes[0].bar(range(len(classes_names)), classes_values, color='steelblue')
        axes[0].set_xticks(range(len(classes_names)))
        axes[0].set_xticklabels(classes_names, rotation=90, ha='right', fontsize=8)
        axes[0].set_xlabel('Classe')
        axes[0].set_ylabel('Nombre d\'images')
        axes[0].set_title('Distribution des images par classe')
        axes[0].grid(True, alpha=0.3)
        
        # Histogram
        axes[1].hist(classes_values, bins=20, color='coral', edgecolor='black')
        axes[1].set_xlabel('Nombre d\'images')
        axes[1].set_ylabel('Nombre de classes')
        axes[1].set_title('Histogramme de distribution')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Graphique sauvegardé: {save_path}")
        
        plt.show()
    
    def split_dataset(self, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_state=42):
        """
        Divise le dataset en train/val/test
        
        Args:
            train_ratio: Proportion d'entraînement
            val_ratio: Proportion de validation
            test_ratio: Proportion de test
            random_state: Seed pour reproductibilité
        
        Returns:
            dict: Mapping des splits
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, \
            "Les proportions doivent sommer à 1"
        
        print(f"\n📂 Division du dataset ({train_ratio}/{val_ratio}/{test_ratio})...")
        
        splits = {'train': [], 'val': [], 'test': []}
        
        for class_name in tqdm(self.classes, desc="Split par classe"):
            class_path = self.data_dir / class_name
            images = list(class_path.glob('*.jpg')) + list(class_path.glob('*.png'))
            
            # Split train et temp (val+test)
            train_imgs, temp_imgs = train_test_split(
                images,
                train_size=train_ratio,
                random_state=random_state
            )
            
            # Split val et test
            if test_ratio > 0:
                val_size = val_ratio / (val_ratio + test_ratio)
                val_imgs, test_imgs = train_test_split(
                    temp_imgs,
                    train_size=val_size,
                    random_state=random_state
                )
            else:
                val_imgs = temp_imgs
                test_imgs = []
            
            splits['train'].extend([(str(img), class_name) for img in train_imgs])
            splits['val'].extend([(str(img), class_name) for img in val_imgs])
            splits['test'].extend([(str(img), class_name) for img in test_imgs])
        
        print(f"\n✅ Division terminée:")
        print(f"  • Train: {len(splits['train'])} images")
        print(f"  • Val: {len(splits['val'])} images")
        print(f"  • Test: {len(splits['test'])} images")
        
        # Sauvegarder le split
        split_info = {
            'train': splits['train'],
            'val': splits['val'],
            'test': splits['test'],
            'train_ratio': train_ratio,
            'val_ratio': val_ratio,
            'test_ratio': test_ratio,
            'random_state': random_state
        }
        
        with open(self.output_dir / 'data_split.json', 'w') as f:
            json.dump(split_info, f, indent=2)
        
        return splits
    
    def create_split_directories(self, splits):
        """
        Crée des dossiers train/val/test avec liens symboliques
        
        Args:
            splits: Dictionnaire des splits
        """
        print("\n📁 Création des dossiers de split...")
        
        for split_name, images in splits.items():
            split_dir = self.output_dir / split_name
            
            # Créer les dossiers de classe
            for class_name in self.classes:
                class_dir = split_dir / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
            
            # Copier ou créer des liens symboliques
            for img_path, class_name in tqdm(images, desc=f"Copie {split_name}"):
                src = Path(img_path)
                dst = split_dir / class_name / src.name
                
                # Copier le fichier
                shutil.copy2(src, dst)
        
        print("✅ Dossiers créés avec succès!")
    
    def balance_classes(self, method='oversample', target_count=None):
        """
        Équilibre les classes du dataset
        
        Args:
            method: 'oversample' ou 'undersample'
            target_count: Nombre cible d'images par classe
        """
        print(f"\n⚖️ Équilibrage des classes (méthode: {method})...")
        
        if target_count is None:
            if method == 'oversample':
                target_count = max(self.class_counts.values())
            else:
                target_count = min(self.class_counts.values())
        
        balanced_dir = self.output_dir / 'balanced'
        balanced_dir.mkdir(parents=True, exist_ok=True)
        
        for class_name in tqdm(self.classes, desc="Équilibrage"):
            class_path = self.data_dir / class_name
            images = list(class_path.glob('*.jpg')) + list(class_path.glob('*.png'))
            
            balanced_class_dir = balanced_dir / class_name
            balanced_class_dir.mkdir(exist_ok=True)
            
            current_count = len(images)
            
            if method == 'oversample' and current_count < target_count:
                # Dupliquer des images
                while len(images) < target_count:
                    images.extend(images[:target_count - len(images)])
            elif method == 'undersample' and current_count > target_count:
                # Échantillonner aléatoirement
                images = np.random.choice(images, target_count, replace=False).tolist()
            
            # Copier les images
            for i, img_path in enumerate(images[:target_count]):
                src = Path(img_path)
                dst = balanced_class_dir / f"{class_name}_{i}{src.suffix}"
                shutil.copy2(src, dst)
        
        print(f"✅ Dataset équilibré créé avec {target_count} images par classe")
        return balanced_dir


def calculate_mean_std(data_dir, sample_size=1000):
    """
    Calcule la moyenne et l'écart-type du dataset pour normalisation
    
    Args:
        data_dir: Dossier des données
        sample_size: Nombre d'images à échantillonner
    
    Returns:
        tuple: (mean, std) pour chaque channel RGB
    """
    print(f"\n📊 Calcul de mean/std sur {sample_size} images...")
    
    data_path = Path(data_dir)
    all_images = []
    
    for class_dir in data_path.iterdir():
        if class_dir.is_dir():
            all_images.extend(list(class_dir.glob('*.jpg'))[:sample_size // 10])
    
    # Échantillonner si trop d'images
    if len(all_images) > sample_size:
        all_images = np.random.choice(all_images, sample_size, replace=False)
    
    means = []
    stds = []
    
    for img_path in tqdm(all_images, desc="Calcul"):
        img = Image.open(img_path).convert('RGB')
        img = np.array(img) / 255.0
        
        means.append(img.mean(axis=(0, 1)))
        stds.append(img.std(axis=(0, 1)))
    
    mean = np.array(means).mean(axis=0)
    std = np.array(stds).mean(axis=0)
    
    print(f"\n✅ Statistiques calculées:")
    print(f"  • Mean RGB: {mean}")
    print(f"  • Std RGB: {std}")
    
    return mean, std


def visualize_samples(data_dir, num_samples=5, save_path=None):
    """
    Visualise des exemples aléatoires de chaque classe
    
    Args:
        data_dir: Dossier des données
        num_samples: Nombre d'exemples par classe
        save_path: Chemin pour sauvegarder la visualisation
    """
    data_path = Path(data_dir)
    classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    
    num_classes = len(classes)
    fig, axes = plt.subplots(num_samples, num_classes, figsize=(num_classes * 3, num_samples * 3))
    
    for col, class_name in enumerate(classes):
        class_path = data_path / class_name
        images = list(class_path.glob('*.jpg'))[:num_samples]
        
        for row, img_path in enumerate(images):
            try:
                img = Image.open(img_path)
                
                if num_classes > 1:
                    ax = axes[row, col] if num_samples > 1 else axes[col]
                else:
                    ax = axes[row]
                
                ax.imshow(img)
                ax.axis('off')
                
                if row == 0:
                    ax.set_title(class_name.replace('_', ' ')[:30], fontsize=9)
            except Exception as e:
                print(f"Erreur avec {img_path}: {e}")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Visualisation sauvegardée: {save_path}")
    
    plt.show()


if __name__ == '__main__':
    # Exemple d'utilisation
    print("🌿 Utilitaires de Prétraitement - PlantDisease Dataset\n")
    
    # Configuration
    DATA_DIR = '../data/raw'
    OUTPUT_DIR = '../data/processed'
    
    if not Path(DATA_DIR).exists():
        print(f"❌ Dossier {DATA_DIR} introuvable")
        print("⚠️ Téléchargez d'abord le dataset depuis Kaggle")
    else:
        # Initialiser le preprocessor
        preprocessor = DataPreprocessor(DATA_DIR, OUTPUT_DIR)
        
        # Analyser le dataset
        stats = preprocessor.analyze_dataset()
        
        # Vérifier l'intégrité
        corrupted = preprocessor.check_image_integrity()
        
        # Visualiser la distribution
        preprocessor.visualize_class_distribution(
            save_path=Path(OUTPUT_DIR) / 'class_distribution.png'
        )
        
        # Diviser le dataset
        splits = preprocessor.split_dataset(
            train_ratio=0.8,
            val_ratio=0.15,
            test_ratio=0.05
        )
        
        # Calculer mean/std
        mean, std = calculate_mean_std(DATA_DIR)
        
        print("\n✅ Prétraitement terminé!")
