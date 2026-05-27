"""
Application Web Flask pour la Détection de Maladies des Plantes
----------------------------------------------------------------
Interface utilisateur pour tester le modèle de deep learning
"""

from flask import Flask, request, render_template, jsonify
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import json
import os
from pathlib import Path

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Configuration
MODEL_PATH = 'models/best_model.h5'
CLASSES_PATH = 'models/classes.json'
METADATA_PATH = 'models/model_metadata.json'
IMG_SIZE = (224, 224)

# Charger le modèle et les classes
model = None
classes = None
metadata = None

def load_model_and_classes():
    """Charge le modèle et les informations de classes"""
    global model, classes, metadata
    
    try:
        # Charger le modèle
        model_path = Path(MODEL_PATH)
        if model_path.exists():
            model = keras.models.load_model(MODEL_PATH)
            print(f"✅ Modèle chargé depuis {MODEL_PATH}")
        else:
            print(f"❌ Modèle introuvable à {MODEL_PATH}")
            return False
        
        # Charger les classes
        classes_path = Path(CLASSES_PATH)
        if classes_path.exists():
            with open(CLASSES_PATH, 'r') as f:
                classes = json.load(f)
            print(f"✅ {len(classes)} classes chargées")
        else:
            print(f"❌ Fichier classes introuvable à {CLASSES_PATH}")
            return False
        
        # Charger les métadonnées
        metadata_path = Path(METADATA_PATH)
        if metadata_path.exists():
            with open(METADATA_PATH, 'r') as f:
                metadata = json.load(f)
            print(f"✅ Métadonnées chargées")
        
        return True
    
    except Exception as e:
        print(f"❌ Erreur lors du chargement: {e}")
        return False

def preprocess_image(image_bytes):
    """
    Prétraite une image pour la prédiction
    
    Args:
        image_bytes: Bytes de l'image
    
    Returns:
        np.array: Image prétraitée
    """
    # Charger l'image depuis les bytes
    img = Image.open(io.BytesIO(image_bytes))
    
    # Convertir en RGB si nécessaire
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Redimensionner
    img = img.resize(IMG_SIZE)
    
    # Convertir en array et normaliser
    img_array = np.array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def predict_disease(image_bytes, top_k=5):
    """
    Prédit la maladie d'une plante
    
    Args:
        image_bytes: Bytes de l'image
        top_k: Nombre de prédictions à retourner
    
    Returns:
        dict: Résultats de prédiction
    """
    if model is None or classes is None:
        return {'error': 'Modèle non chargé'}
    
    try:
        # Prétraiter l'image
        img_array = preprocess_image(image_bytes)
        
        # Prédire
        predictions = model.predict(img_array, verbose=0)
        
        # Obtenir les top-k prédictions
        top_indices = np.argsort(predictions[0])[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            class_name = classes[idx]
            confidence = float(predictions[0][idx])
            
            # Extraire des informations sur la maladie
            parts = class_name.split('___')
            plant = parts[0] if len(parts) > 0 else class_name
            disease = parts[1] if len(parts) > 1 else 'Unknown'
            
            results.append({
                'rank': len(results) + 1,
                'class': class_name,
                'plant': plant.replace('_', ' ').title(),
                'disease': disease.replace('_', ' ').title(),
                'confidence': confidence,
                'confidence_percent': f"{confidence * 100:.2f}%"
            })
        
        # Déterminer si la plante est saine ou malade
        top_prediction = results[0]
        is_healthy = 'healthy' in top_prediction['disease'].lower()
        
        return {
            'success': True,
            'predicted_class': top_prediction['class'],
            'plant': top_prediction['plant'],
            'disease': top_prediction['disease'],
            'confidence': top_prediction['confidence'],
            'is_healthy': is_healthy,
            'status': 'Saine' if is_healthy else 'Malade',
            'top_predictions': results
        }
    
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

@app.route('/')
def index():
    """Page d'accueil"""
    return render_template('index.html', metadata=metadata)

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint de prédiction"""
    if 'file' not in request.files:
        return jsonify({'error': 'Aucun fichier fourni'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'Aucun fichier sélectionné'}), 400
    
    if file:
        try:
            # Lire les bytes de l'image
            image_bytes = file.read()
            
            # Prédire
            result = predict_disease(image_bytes)
            
            if result.get('success'):
                return jsonify(result), 200
            else:
                return jsonify(result), 500
        
        except Exception as e:
            return jsonify({'error': f'Erreur lors de la prédiction: {str(e)}'}), 500
    
    return jsonify({'error': 'Erreur inconnue'}), 500

@app.route('/health')
def health():
    """Endpoint de santé"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'classes_loaded': classes is not None,
        'num_classes': len(classes) if classes else 0
    })

if __name__ == '__main__':
    # Charger le modèle au démarrage
    if load_model_and_classes():
        print("\n" + "="*60)
        print("🌿 Application de Détection de Maladies des Plantes")
        print("="*60)
        print(f"\n📊 Statistiques:")
        print(f"  • Nombre de classes: {len(classes)}")
        if metadata:
            print(f"  • Précision du modèle: {metadata.get('metrics', {}).get('accuracy', 'N/A'):.2%}")
        print(f"\n🚀 Serveur démarré sur http://localhost:5000")
        print("\n" + "="*60 + "\n")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("\n❌ Impossible de démarrer l'application: modèle non chargé")
        print("⚠️ Assurez-vous d'avoir entraîné le modèle d'abord avec le notebook")
