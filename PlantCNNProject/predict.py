#!/usr/bin/env python3
"""
Script de Prédiction en Ligne de Commande
-----------------------------------------
Permet de faire des prédictions sur des images individuelles
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras


class PlantDiseasePredictor:
    """Classe pour faire des prédictions de maladies des plantes"""
    
    def __init__(self, model_path, classes_path, img_size=(224, 224)):
        """
        Initialise le prédicteur
        
        Args:
            model_path: Chemin vers le modèle .h5
            classes_path: Chemin vers le fichier classes.json
            img_size: Taille des images
        """
        self.img_size = img_size
        
        # Charger le modèle
        print(f"🔧 Chargement du modèle: {model_path}")
        self.model = keras.models.load_model(model_path)
        
        # Charger les classes
        with open(classes_path, 'r') as f:
            self.classes = json.load(f)
        
        print(f"✅ Modèle chargé avec {len(self.classes)} classes")
    
    def preprocess_image(self, image_path):
        """
        Prétraite une image pour la prédiction
        
        Args:
            image_path: Chemin vers l'image
        
        Returns:
            np.array: Image prétraitée
        """
        # Charger l'image
        img = Image.open(image_path).convert('RGB')
        
        # Redimensionner
        img = img.resize(self.img_size)
        
        # Convertir en array et normaliser
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self, image_path, top_k=5):
        """
        Fait une prédiction sur une image
        
        Args:
            image_path: Chemin vers l'image
            top_k: Nombre de prédictions à retourner
        
        Returns:
            dict: Résultats de prédiction
        """
        # Prétraiter
        img_array = self.preprocess_image(image_path)
        
        # Prédire
        predictions = self.model.predict(img_array, verbose=0)
        
        # Obtenir les top-k prédictions
        top_indices = np.argsort(predictions[0])[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            class_name = self.classes[idx]
            confidence = float(predictions[0][idx])
            
            # Extraire plante et maladie
            parts = class_name.split('___')
            plant = parts[0] if len(parts) > 0 else class_name
            disease = parts[1] if len(parts) > 1 else 'Unknown'
            
            results.append({
                'rank': len(results) + 1,
                'class': class_name,
                'plant': plant.replace('_', ' '),
                'disease': disease.replace('_', ' '),
                'confidence': confidence,
                'confidence_percent': f"{confidence * 100:.2f}%"
            })
        
        # Déterminer si saine ou malade
        top_prediction = results[0]
        is_healthy = 'healthy' in top_prediction['disease'].lower()
        
        return {
            'image': str(image_path),
            'predicted_class': top_prediction['class'],
            'plant': top_prediction['plant'],
            'disease': top_prediction['disease'],
            'confidence': top_prediction['confidence'],
            'is_healthy': is_healthy,
            'status': '✅ Saine' if is_healthy else '⚠️ Malade',
            'top_predictions': results
        }
    
    def predict_batch(self, image_paths, top_k=5):
        """
        Fait des prédictions sur plusieurs images
        
        Args:
            image_paths: Liste de chemins d'images
            top_k: Nombre de prédictions par image
        
        Returns:
            list: Liste de résultats
        """
        results = []
        
        for img_path in image_paths:
            try:
                result = self.predict(img_path, top_k)
                results.append(result)
            except Exception as e:
                results.append({
                    'image': str(img_path),
                    'error': str(e)
                })
        
        return results


def print_result(result, verbose=False):
    """Affiche un résultat de prédiction de manière formatée"""
    print("\n" + "="*60)
    print(f"📷 Image: {result['image']}")
    print("="*60)
    
    if 'error' in result:
        print(f"❌ Erreur: {result['error']}")
        return
    
    # Statut principal
    status_icon = "✅" if result['is_healthy'] else "⚠️"
    print(f"\n{status_icon} Statut: {result['status']}")
    print(f"🌱 Plante: {result['plant']}")
    print(f"🦠 Maladie: {result['disease']}")
    print(f"📊 Confiance: {result['confidence_percent']}")
    
    if verbose:
        print(f"\n📋 Top {len(result['top_predictions'])} prédictions:")
        print("-" * 60)
        for pred in result['top_predictions']:
            icon = "✓" if pred['rank'] == 1 else " "
            print(f"{icon} {pred['rank']}. {pred['disease']} ({pred['plant']})")
            print(f"   Confiance: {pred['confidence_percent']}")
    
    print("="*60)


def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(
        description='🌿 Détection de Maladies des Plantes - Prédiction CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  # Prédiction simple
  python predict.py image.jpg
  
  # Prédiction avec top-10
  python predict.py image.jpg --top-k 10
  
  # Prédiction sur plusieurs images
  python predict.py image1.jpg image2.jpg image3.jpg
  
  # Mode verbeux
  python predict.py image.jpg --verbose
  
  # Sauvegarder les résultats en JSON
  python predict.py image.jpg --output results.json
  
  # Prédiction sur un dossier
  python predict.py images/*.jpg
        """
    )
    
    parser.add_argument(
        'images',
        nargs='+',
        help='Chemin(s) vers l\'image ou les images à analyser'
    )
    
    parser.add_argument(
        '--model',
        default='models/best_model.h5',
        help='Chemin vers le modèle (défaut: models/best_model.h5)'
    )
    
    parser.add_argument(
        '--classes',
        default='models/classes.json',
        help='Chemin vers le fichier de classes (défaut: models/classes.json)'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Nombre de prédictions à afficher (défaut: 5)'
    )
    
    parser.add_argument(
        '--output',
        '-o',
        help='Fichier JSON de sortie pour sauvegarder les résultats'
    )
    
    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Mode verbeux (affiche toutes les prédictions)'
    )
    
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Mode batch (traite toutes les images avant d\'afficher)'
    )
    
    args = parser.parse_args()
    
    # Vérifier les fichiers
    model_path = Path(args.model)
    classes_path = Path(args.classes)
    
    if not model_path.exists():
        print(f"❌ Erreur: Modèle introuvable à {model_path}")
        print("⚠️ Entraînez d'abord le modèle avec le notebook")
        sys.exit(1)
    
    if not classes_path.exists():
        print(f"❌ Erreur: Fichier de classes introuvable à {classes_path}")
        sys.exit(1)
    
    # Initialiser le prédicteur
    try:
        predictor = PlantDiseasePredictor(
            model_path=str(model_path),
            classes_path=str(classes_path)
        )
    except Exception as e:
        print(f"❌ Erreur lors du chargement du modèle: {e}")
        sys.exit(1)
    
    # Faire les prédictions
    print(f"\n🔍 Analyse de {len(args.images)} image(s)...\n")
    
    if args.batch:
        # Mode batch: toutes les prédictions d'un coup
        results = predictor.predict_batch(args.images, top_k=args.top_k)
        
        # Afficher les résultats
        for result in results:
            print_result(result, verbose=args.verbose)
    else:
        # Mode streaming: une par une
        results = []
        for img_path in args.images:
            try:
                result = predictor.predict(img_path, top_k=args.top_k)
                results.append(result)
                print_result(result, verbose=args.verbose)
            except Exception as e:
                result = {'image': str(img_path), 'error': str(e)}
                results.append(result)
                print_result(result)
    
    # Sauvegarder les résultats si demandé
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Résultats sauvegardés: {output_path}")
    
    # Statistiques finales
    print("\n" + "="*60)
    print("📊 STATISTIQUES")
    print("="*60)
    
    total = len(results)
    healthy = sum(1 for r in results if r.get('is_healthy', False))
    diseased = sum(1 for r in results if not r.get('is_healthy', True) and 'error' not in r)
    errors = sum(1 for r in results if 'error' in r)
    
    print(f"  • Total d'images: {total}")
    print(f"  • Plantes saines: {healthy} ({healthy/total*100:.1f}%)")
    print(f"  • Plantes malades: {diseased} ({diseased/total*100:.1f}%)")
    if errors > 0:
        print(f"  • Erreurs: {errors}")
    
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
