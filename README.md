# Stock Optimizer (Flask + ML) - Production

Projet de production ERP pour:

- prédiction de la demande M+1 par article
- optimisation de stock (Safety Stock, Reorder Point, EOQ)
- classification ABC basée uniquement sur `qty_sold`
- recommandation fournisseur multicritère

Règle métier appliquée partout: **la demande = `qty_sold`**.  
Les retours (`qty_return`) sont traités séparément, jamais soustraits en `qty_net`.

## 1) Arborescence

```text
stock_optimizer/
├── ml/
│   ├── data_pipeline.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── predict.py
│   ├── abc_classification.py
│   ├── stock_optimizer.py
│   ├── supplier_recommendation.py
│   └── pipeline_runner.py
├── app/
│   ├── __init__.py
│   ├── services.py
│   ├── routes/
│   │   ├── dashboard.py
│   │   ├── predictions.py
│   │   ├── stock.py
│   │   ├── suppliers.py
│   │   ├── models.py
│   │   └── retraining.py
│   ├── templates/
│   └── static/
├── models/
├── results/
├── figures/
├── tests/
├── config.py
├── scheduler.py
├── pipeline_cli.py
└── run.py
```

## 2) Installation

```powershell
cd C:\Users\hp\Desktop\last_version3\stock_optimizer
"C:\Users\hp\anaconda3\envs\timellm_env\python.exe" -m pip install -r requirements.txt
```

Configurer `.env` à partir de `.env.example`.

## 3) Exécution pipeline ML

Réentraînement complet (4 modèles + GridSearchCV + best model):

```powershell
"C:\Users\hp\anaconda3\envs\timellm_env\python.exe" pipeline_cli.py --action train --cutoff 2026-01
```

Prévision + optimisation uniquement:

```powershell
"C:\Users\hp\anaconda3\envs\timellm_env\python.exe" pipeline_cli.py --action forecast
```

Réentraînement mensuel incrémental:

```powershell
"C:\Users\hp\anaconda3\envs\timellm_env\python.exe" pipeline_cli.py --action monthly
```

## 4) Lancer l'application Flask

```powershell
cd C:\Users\hp\Desktop\last_version3\stock_optimizer
"C:\Users\hp\anaconda3\envs\timellm_env\python.exe" run.py
```

Puis ouvrir `http://localhost:5000`

## 5) Pages disponibles

- Dashboard
- Prédictions
- Stock
- Fournisseurs
- Modèles
- Réentraînement

## 6) Tests unitaires

```powershell
"C:\Users\hp\anaconda3\envs\timellm_env\python.exe" -m pytest -q
```

Tests inclus:

- calcul EOQ
- scoring fournisseur
- `create_features()`

