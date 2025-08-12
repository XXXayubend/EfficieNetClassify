# Classification d'Architectures

Fine-tuned EfficieNet pretrained model for custom-data to task classify five style and create a systeme for application

## Structure
- `App/` : Backend
- `App/Api/` : Flask API
- `frontend/` : Frontend for application
- `scripts/` : data preprocessing data & create model & train model
- `scripts/checkponts/` : Weigth of model
- `scripts/evaluation_results/` : result for evaluate model
- `scripts/results/` : la partie front du projet

## Utilisation
```bash
python vit_train.py
python evaluate.py --model_path checkpoints/best_model.pth
python app.py 
npm start