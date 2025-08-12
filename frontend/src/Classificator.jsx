import React, { useState, useRef, useEffect } from 'react';
import './App.css';

function Classificator() {
  const [image, setImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const canvasRef = useRef(null);

  // Charger l'historique au démarrage
  useEffect(() => {
    fetchHistory();
  }, []);

  // Gestion de l'upload d'image
  const backendUrl = 'http://localhost:5000';
  const handleImageUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.crossOrigin = "Anonymous";
      img.onload = () => {
        setPreviewUrl(e.target.result);
        setImage(img);
        setResult(null);
        setError(null);
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  };

  // Nouvelle fonction dans Classificator.jsx
function applyGammaCorrection(ctx, gamma) {
    const imageData = ctx.getImageData(0, 0, 224, 224);
    const data = imageData.data;
    
    for (let i = 0; i < data.length; i += 4) {
        // Appliquer correction gamma seulement aux canaux RGB
        for (let j = 0; j < 3; j++) {
            const normalized = data[i + j] / 255;
            const corrected = Math.pow(normalized, gamma) * 255;
            data[i + j] = corrected;
        }
    }
    
    ctx.putImageData(imageData, 0, 0);
}

  const classifyImage = async () => {
    setResult(null);
    setError(null);
    if (!image) return;
    
    setLoading(true);
    // setError(null);
    
    try {
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');

        await new Promise((resolve) => {
          if (image.complete) resolve();
          else image.onload = resolve;
        });
        
        canvas.width = 224;
        canvas.height = 224;
        ctx.fillStyle = 'black';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        const ratio = Math.min(
          canvas.width / image.width, 
          canvas.height / image.height
        );

        const newWidth = image.width * ratio;
        const newHeight = image.height * ratio;
        const x = (canvas.width - newWidth) / 2;
        const y = (canvas.height - newHeight) / 2;
        
        ctx.drawImage(
          image,
          x, y, newWidth, newHeight
        );

        const debugUrl = canvas.toDataURL();
        console.log("Image canvas preview:", debugUrl);
        
        // Récupérer les données d'image
        const imageData = ctx.getImageData(0, 0, 224, 224);
        const data = imageData.data;
        
        // Conversion optimisée des pixels
        const pixels = [];
        for (let i = 0; i < data.length; i += 4) {
            pixels.push(data[i]);      
            pixels.push(data[i + 1]);  
            pixels.push(data[i + 2]);  
        }

        // Validation des données
        const expectedSize = 224 * 224 * 3;
        if (pixels.length !== expectedSize) {
            console.error("Données incorrectes:", {
                reçu: pixels.length,
                attendu: expectedSize,
                premières: pixels.slice(0, 10),
                dernières: pixels.slice(-10)
            });
            throw new Error(`Taille incorrecte des données: ${pixels.length} au lieu de ${expectedSize}`);
        }

        // Verfification des valeurs mean
        const pixelSum = pixels.reduce((sum, val) => sum + val, 0);
        const pixelAvg = pixelSum / pixels.length;
        console.log("Moyenne des pixels:", pixelAvg);
        if (pixelAvg > 180) {
          applyGammaCorrection(ctx, 0.5);
            // throw new Error("Image trop claire (moyenne > 250)");
        }

        console.log("Premières valeurs des pixels:", pixels.slice(0, 10));
        console.log("Dernières valeurs des pixels:", pixels.slice(-10));
        
        // Envoi au serveur
        const response = await fetch(`${backendUrl}/classify?t=${Date.now()}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ data: pixels }),
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || 'Erreur lors de la classification');
        }

        const responseData = await response.json();
        setResult(responseData);
        fetchHistory();
        
    } catch (err) {
        setError(err.message);
        console.error('Erreur:', err);
    } finally {
        setLoading(false);
    }
};

  const fetchHistory = async () => {
    try {
      const response = await fetch(`${backendUrl}/history?limit=10&t=${Date.now()}`);
      if (!response.ok) {
        throw new Error('Erreur lors de la récupération de l\'historique');
      }
      const historyData = await response.json();
      setHistory(historyData);
    } catch (err) {
      setError(err.message);
      console.error('Erreur:', err);
    }
  };

  return (
    <div className="container">
      <header>
        <h1>Architecture Classifier</h1>
        <p>Identifiez le style architectural d'un bâtiment</p>
      </header>
      
      <main>
        <div className="upload-section">
          <div className="image-container">
            {previewUrl ? (
              <>
                <img 
                  src={previewUrl} 
                  alt="Preview" 
                  className="preview-image"
                />
                <button 
                  onClick={classifyImage} 
                  disabled={loading}
                  className="classify-btn"
                >
                  {loading ? 'Traitement en cours...' : 'Classer cette image'}
                </button>
              </>
            ) : (
              <label className="upload-label">
                <input 
                  type="file" 
                  accept="image/*" 
                  onChange={handleImageUpload}
                  className="upload-input"
                />
                <div className="upload-placeholder">
                  <span>+</span>
                  <p>Cliquez pour télécharger une image</p>
                </div>
              </label>
            )}
          </div>
          
          <div className="result-section">
            {result && (
              <div className="result-card">
                <h2>Résultat</h2>
                <div className="result-content">
                  <div className="class-name">{result.class}</div>
                  <div className="confidence">
                    Confiance: {(result.confidence * 100).toFixed(2)}%
                  </div>
                </div>
              </div>
            )}
            
            {error && (
              <div className="error-card">
                <h3>Erreur</h3>
                <p>{error}</p>
              </div>
            )}
          </div>
        </div>
        
        <div className="history-section">
          <div className="history-header">
            <h2>Historique des classifications</h2>
            <button onClick={fetchHistory} className="refresh-btn">
              Actualiser
            </button>
          </div>
          
          {history.length > 0 ? (
            <div className="history-list">
              {history.map((item, index) => (
                <div key={index} className="history-item">
                  {item.image_url && (
                    <img
                      src={`${backendUrl}/uploads/${item.image_url}`}
                      alt="Classification result"
                      className="history-thumbnail"
                    />
                  )}
                  <div className="history-class">{item.result.class}</div>
                  <div className="history-meta">
                    <span>{(item.result.confidence * 100).toFixed(2)}%</span>
                    <span>{new Date(item.timestamp).toLocaleTimeString()}</span>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="empty-history">Aucun historique disponible</p>
          )}
        </div>
      </main>
      
      <footer>
        <p>Application de classification d'architecture © {new Date().getFullYear()}</p>
      </footer>
      
      <canvas ref={canvasRef} style={{ display: 'none' }} />
    </div>
  );
}

export default Classificator;