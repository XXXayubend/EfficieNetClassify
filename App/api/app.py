from flask import Flask, request, jsonify, send_from_directory
from flask_sqlalchemy import SQLAlchemy
import torch
import torch.nn.functional as F
from datetime import datetime
import os
import uuid 
import sys
import numpy as np
from dotenv import load_dotenv
from PIL import Image
import importlib.util
from flask_cors import CORS
from torchvision.models import efficientnet_b0
from torch import nn

load_dotenv()

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

app = Flask(__name__)
CORS(app, resources={
    r"/classify": {"origins": "http://localhost:3000"},
    r"/history": {"origins": "http://localhost:3000"}
})

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

app.config['SQLALCHEMY_DATABASE_URI'] = f'postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    image_filename = db.Column(db.String(200))
    # input_data = db.Column(db.Text)
    predicted_class = db.Column(db.String(100))
    confidence = db.Column(db.Float)
    
    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat(),
            "image_url" : f"{self.image_filename}",
            "result": {
                "class": self.predicted_class,
                "confidence": self.confidence
            }
        }

CHECKPOINT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../scripts/checkpoints_01"))
MODEL_FILE = "model.py"
MODEL_WEIGHTS = "epoch_100.pth"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../scripts")))
# from model import OptimizedEfficientNetArch  


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = efficientnet_b0()
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(in_features, 1024),
    nn.ReLU(),
    nn.BatchNorm1d(1024),
    nn.Dropout(0.3),
    nn.Linear(1024, 512),
    nn.ReLU(),
    nn.BatchNorm1d(512),
    nn.Dropout(0.2),
    nn.Linear(512, 5)  # 5 classes
)
model = model.to(device)
# model = OptimizedEfficientNetArch().to(device)

state_dict = torch.load(
    os.path.join(CHECKPOINT_DIR, MODEL_WEIGHTS),
    map_location=device
)
model.load_state_dict(state_dict)
# from collections import OrderedDict
# new_state_dict = OrderedDict()
# for k, v in state_dict.items():
#     if not k.startswith("base_model."):
#         new_state_dict["base_model." + k] = v
#     else:
#         new_state_dict[k] = v
# model.load_state_dict(new_state_dict, strict=True)
# for param in model.parameters():
#     param.requires_grad = False
model.eval()

# print("Clés du modèle:", model.state_dict().keys())
# print("Clés du checkpoint:", state_dict.keys())

def import_preprocessing():
    """Importe dynamiquement les fonctions de prétraitement"""
    spec = importlib.util.spec_from_file_location(
        "data_preprocessing", 
        os.path.abspath(os.path.join(os.path.dirname(__file__), "../../scripts/data_preprocessing.py"))
    )
    preprocessing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preprocessing)
    return preprocessing

preprocessing = import_preprocessing()
_, val_transform = preprocessing.get_transforms()

CLASS_NAMES = [
    "AmericanFoursquareArchitecture",
    "ArtArchitecture",
    "ByzantineArchitecture",
    "GothicArchitecture",
    "InternationalStyle"
]

history = []

def preprocess_data(input_data):
    try:
        if not isinstance(input_data, list):
            raise TypeError(f"Type de données incorrect: {type(input_data)} (liste attendue)")
        
        array = np.array(input_data, dtype=np.uint8).reshape((224, 224, 3))
        array = array[..., :3]

        pixel_mean = np.mean(array)
        if pixel_mean > 180:
            array = (array / 255.0) ** 0.5 * 255
            array = array.astype(np.uint8)
            app.logger.warning(f"Correction gamma appliquée (moyenne: {pixel_mean})")
        
        # expected_size = 224 * 224 * 3
        # if array.size != expected_size:
            # raise ValueError(f"Données insuffisantes. Reçu: {array.size}, Attendu au moins: {expected_size}")
        image = Image.fromarray(array)
        
        input_tensor = val_transform(image).unsqueeze(0).to(device)
        return input_tensor
        
    except Exception as e:
        app.logger.error(f"Erreur dans preprocess_data: {str(e)}")
        raise

@app.route('/classify', methods=['POST'])
def classify():
    try:
        # Vérification des données d'entrée
        if not request.json or 'data' not in request.json:
            return jsonify({"error": "Clé 'data' manquante dans la requête"}), 400
        
        data = request.json['data']
        
        # Logs détaillés
        app.logger.info(f"Type des données: {type(data)}")
        app.logger.info(f"Longueur des données: {len(data)}")
        app.logger.info(f"Min: {min(data[:1000])}, Max: {max(data[:1000])}")
        app.logger.info(f"Premières valeurs: {data[:10]}")
        app.logger.info(f"Dernières valeurs: {data[-10:]}")
        
        # Pré-traitement
        input_tensor = preprocess_data(data)

        tensor_mean = input_tensor.mean().item()
        if tensor_mean > 0.7:  # Après normalisation
          app.logger.warning("Tensor trop clair, application de correction supplémentaire")
          input_tensor = torch.clamp(input_tensor * 0.9, 0, 1)
        
        # Debug: sauvegarde de l'image après transformation
        try:
            debug_img = input_tensor.squeeze(0).cpu()
            mean = torch.tensor([0.485, 0.456, 0.406])
            std = torch.tensor([0.229, 0.224, 0.225])
            debug_img = debug_img * std[:, None, None] + mean[:, None, None]
            debug_img = debug_img.permute(1, 2, 0).numpy()
            debug_img = (debug_img * 255).astype(np.uint8)
            debug_filename = f"debug_{datetime.now().strftime('%H%M%S')}.jpg"
            Image.fromarray(debug_img).save(debug_filename)
            app.logger.info(f"Image debug sauvegardée: {debug_filename}")
        except Exception as debug_error:
            app.logger.error(f"Erreur debug image: {str(debug_error)}")
        
        # Classification
        model.eval()  # S'assurer du mode évaluation
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = F.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        # Formatage des résultats
        predicted_class = CLASS_NAMES[predicted_idx.item()]
        confidence_value = confidence.item()
        
        result = {
            "class": predicted_class,
            "confidence": confidence_value
        }
        
        # Sauvegarde de l'image originale
        try:
            array = np.array(data, dtype=np.uint8).reshape((224, 224, 3))
            img = Image.fromarray(array).convert('RGB')  # Conversion explicite
            filename = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex}.jpg"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            img.save(filepath)
            
            # Enregistrement dans la base
            new_prediction = PredictionHistory(
                image_filename=filename,
                predicted_class=predicted_class,
                confidence=confidence_value
            )
            db.session.add(new_prediction)
            db.session.commit()
            app.logger.info(f"Image sauvegardée: {filename}")
        except Exception as db_error:
            app.logger.error(f"Erreur sauvegarde: {str(db_error)}")
        
        return jsonify(result), 200
        
    except Exception as e:
        app.logger.exception("Erreur fatale dans classify")
        return jsonify({"error": str(e)}), 400
    
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/history', methods=['GET'])
def get_history():
    limit = int(request.args.get('limit', 20))
    predictions = PredictionHistory.query.order_by(PredictionHistory.timestamp.desc()).limit(limit).all()
    history_data = [p.to_dict() for p in predictions]
    return jsonify(history_data), 200

@app.after_request
def add_cors_headers(response):
    response.headers.add('Access-Control-Allow-Origin', 'http://localhost:3000')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
    response.headers.add('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
    return response

@app.cli.command("init-db")
def init_db():
    """Initialise ou met à jour la base de données"""
    with app.app_context():
        db.drop_all()
        db.create_all()
    print("Base de données initialisée avec succès!")


if __name__ == '__main__':
    # init_db()
    app.run(host='0.0.0.0', port=5000, debug=True)