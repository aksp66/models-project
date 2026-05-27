"""
Script d'évaluation du modèle de détection de maladies des plantes
------------------------------------------------------------------
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from sklearn.metrics import (
    classification_report, 
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve
)
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Classe pour évaluer le modèle entraîné"""
    
    def __init__(self, model_path, data_dir, classes_path, img_size=(224, 224), batch_size=32):
        """
        Initialise l'évaluateur
        
        Args:
            model_path: Chemin vers le modèle .h5
            data_dir: Dossier contenant les données de test
            classes_path: Chemin vers le fichier classes.json
            img_size: Taille des images
            batch_size: Taille des batchs
        """
        print("🔧 Initialisation de l'évaluateur...")
        
        self.model_path = Path(model_path)
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.batch_size = batch_size
        
        # Charger le modèle
        self.model = keras.models.load_model(model_path)
        print(f"✅ Modèle chargé: {model_path}")
        
        # Charger les classes
        with open(classes_path, 'r') as f:
            self.classes = json.load(f)
        print(f"✅ {len(self.classes)} classes chargées")
        
        # Préparer le générateur de données
        self.datagen = ImageDataGenerator(rescale=1./255)
        self.generator = self.datagen.flow_from_directory(
            data_dir,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        self.y_true = None
        self.y_pred = None
        self.y_pred_proba = None
        
    def predict(self):
        """Génère les prédictions sur l'ensemble de test"""
        print("\n🔍 Génération des prédictions...")
        
        # Prédire
        self.y_pred_proba = self.model.predict(self.generator, verbose=1)
        self.y_pred = np.argmax(self.y_pred_proba, axis=1)
        self.y_true = self.generator.classes
        
        print(f"✅ {len(self.y_pred)} prédictions générées")
        
    def calculate_metrics(self):
        """Calcule toutes les métriques d'évaluation"""
        if self.y_pred is None:
            self.predict()
        
        print("\n📊 Calcul des métriques...")
        
        # Accuracy
        accuracy = accuracy_score(self.y_true, self.y_pred)
        
        # Precision, Recall, F1-Score
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_true, self.y_pred, average='weighted', zero_division=0
        )
        
        # Top-k Accuracy
        top3_accuracy = self._calculate_topk_accuracy(k=3)
        top5_accuracy = self._calculate_topk_accuracy(k=5)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'top3_accuracy': top3_accuracy,
            'top5_accuracy': top5_accuracy
        }
        
        print("\n✅ Métriques globales:")
        print(f"  • Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  • Precision: {precision:.4f}")
        print(f"  • Recall: {recall:.4f}")
        print(f"  • F1-Score: {f1:.4f}")
        print(f"  • Top-3 Accuracy: {top3_accuracy:.4f} ({top3_accuracy*100:.2f}%)")
        print(f"  • Top-5 Accuracy: {top5_accuracy:.4f} ({top5_accuracy*100:.2f}%)")
        
        return metrics
    
    def _calculate_topk_accuracy(self, k=3):
        """Calcule la top-k accuracy"""
        top_k_preds = np.argsort(self.y_pred_proba, axis=1)[:, -k:]
        correct = 0
        for i, true_label in enumerate(self.y_true):
            if true_label in top_k_preds[i]:
                correct += 1
        return correct / len(self.y_true)
    
    def generate_classification_report(self, save_path=None):
        """Génère un rapport de classification détaillé"""
        if self.y_pred is None:
            self.predict()
        
        print("\n📋 Génération du rapport de classification...")
        
        report = classification_report(
            self.y_true,
            self.y_pred,
            target_names=self.classes,
            digits=4
        )
        
        print(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
            print(f"✅ Rapport sauvegardé: {save_path}")
        
        return report
    
    def plot_confusion_matrix(self, save_path=None, normalize=False):
        """Visualise la matrice de confusion"""
        if self.y_pred is None:
            self.predict()
        
        print("\n📊 Génération de la matrice de confusion...")
        
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=(20, 16))
        sns.heatmap(
            cm,
            annot=True,
            fmt='.2f' if normalize else 'd',
            cmap='Blues',
            xticklabels=self.classes,
            yticklabels=self.classes,
            cbar_kws={'label': 'Proportion' if normalize else 'Nombre'}
        )
        plt.title('Matrice de Confusion' + (' Normalisée' if normalize else ''),
                  fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('Vraie classe', fontsize=12)
        plt.xlabel('Classe prédite', fontsize=12)
        plt.xticks(rotation=90, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Matrice de confusion sauvegardée: {save_path}")
        
        plt.show()
    
    def analyze_errors(self, top_n=10, save_path=None):
        """Analyse les erreurs les plus fréquentes"""
        if self.y_pred is None:
            self.predict()
        
        print(f"\n❌ Analyse des {top_n} erreurs les plus fréquentes...")
        
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        # Trouver les confusions les plus fréquentes
        errors = []
        for i in range(len(self.classes)):
            for j in range(len(self.classes)):
                if i != j and cm[i, j] > 0:
                    errors.append({
                        'true_class': self.classes[i],
                        'predicted_class': self.classes[j],
                        'count': cm[i, j],
                        'percentage': (cm[i, j] / cm[i].sum()) * 100
                    })
        
        errors_df = pd.DataFrame(errors).sort_values('count', ascending=False).head(top_n)
        
        print(errors_df.to_string(index=False))
        
        if save_path:
            errors_df.to_csv(save_path, index=False)
            print(f"✅ Analyse des erreurs sauvegardée: {save_path}")
        
        return errors_df
    
    def per_class_performance(self, save_path=None):
        """Analyse les performances par classe"""
        if self.y_pred is None:
            self.predict()
        
        print("\n📊 Performances par classe...")
        
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_true,
            self.y_pred,
            average=None,
            zero_division=0
        )
        
        results = pd.DataFrame({
            'class': self.classes,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'support': support
        })
        
        # Trier par F1-Score
        results = results.sort_values('f1_score', ascending=False)
        
        print("\n✅ Top 10 meilleures classes:")
        print(results.head(10).to_string(index=False))
        
        print("\n⚠️ Top 10 classes à améliorer:")
        print(results.tail(10).to_string(index=False))
        
        if save_path:
            results.to_csv(save_path, index=False)
            print(f"✅ Performances par classe sauvegardées: {save_path}")
        
        return results
    
    def plot_per_class_metrics(self, save_path=None):
        """Visualise les métriques par classe"""
        results = self.per_class_performance()
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        
        # Precision
        axes[0, 0].barh(range(len(results)), results['precision'], color='steelblue')
        axes[0, 0].set_yticks(range(len(results)))
        axes[0, 0].set_yticklabels(results['class'], fontsize=8)
        axes[0, 0].set_xlabel('Precision')
        axes[0, 0].set_title('Precision par Classe')
        axes[0, 0].grid(True, alpha=0.3, axis='x')
        
        # Recall
        axes[0, 1].barh(range(len(results)), results['recall'], color='coral')
        axes[0, 1].set_yticks(range(len(results)))
        axes[0, 1].set_yticklabels(results['class'], fontsize=8)
        axes[0, 1].set_xlabel('Recall')
        axes[0, 1].set_title('Recall par Classe')
        axes[0, 1].grid(True, alpha=0.3, axis='x')
        
        # F1-Score
        axes[1, 0].barh(range(len(results)), results['f1_score'], color='mediumseagreen')
        axes[1, 0].set_yticks(range(len(results)))
        axes[1, 0].set_yticklabels(results['class'], fontsize=8)
        axes[1, 0].set_xlabel('F1-Score')
        axes[1, 0].set_title('F1-Score par Classe')
        axes[1, 0].grid(True, alpha=0.3, axis='x')
        
        # Support
        axes[1, 1].barh(range(len(results)), results['support'], color='mediumpurple')
        axes[1, 1].set_yticks(range(len(results)))
        axes[1, 1].set_yticklabels(results['class'], fontsize=8)
        axes[1, 1].set_xlabel('Support (nombre d\'images)')
        axes[1, 1].set_title('Support par Classe')
        axes[1, 1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Graphique sauvegardé: {save_path}")
        
        plt.show()
    
    def generate_full_report(self, output_dir):
        """Génère un rapport d'évaluation complet"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*60)
        print("📊 GÉNÉRATION DU RAPPORT COMPLET D'ÉVALUATION")
        print("="*60)
        
        # 1. Prédictions
        self.predict()
        
        # 2. Métriques globales
        metrics = self.calculate_metrics()
        with open(output_dir / 'global_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # 3. Rapport de classification
        self.generate_classification_report(output_dir / 'classification_report.txt')
        
        # 4. Matrice de confusion
        self.plot_confusion_matrix(output_dir / 'confusion_matrix.png')
        self.plot_confusion_matrix(output_dir / 'confusion_matrix_normalized.png', normalize=True)
        
        # 5. Analyse des erreurs
        self.analyze_errors(save_path=output_dir / 'most_confused_classes.csv')
        
        # 6. Performances par classe
        self.per_class_performance(save_path=output_dir / 'per_class_performance.csv')
        self.plot_per_class_metrics(save_path=output_dir / 'per_class_metrics.png')
        
        print("\n" + "="*60)
        print("✅ RAPPORT COMPLET GÉNÉRÉ!")
        print(f"📁 Dossier: {output_dir}")
        print("="*60)


if __name__ == '__main__':
    print("🌿 Évaluation du Modèle - PlantDisease Detection\n")
    
    # Configuration
    MODEL_PATH = '../models/best_model.h5'
    DATA_DIR = '../data/raw'  # ou '../data/processed/val'
    CLASSES_PATH = '../models/classes.json'
    OUTPUT_DIR = '../evaluation_results'
    
    if not Path(MODEL_PATH).exists():
        print(f"❌ Modèle introuvable: {MODEL_PATH}")
        print("⚠️ Entraînez d'abord le modèle avec le notebook")
    elif not Path(DATA_DIR).exists():
        print(f"❌ Données introuvables: {DATA_DIR}")
        print("⚠️ Téléchargez d'abord le dataset")
    else:
        # Initialiser l'évaluateur
        evaluator = ModelEvaluator(
            model_path=MODEL_PATH,
            data_dir=DATA_DIR,
            classes_path=CLASSES_PATH
        )
        
        # Générer le rapport complet
        evaluator.generate_full_report(OUTPUT_DIR)
