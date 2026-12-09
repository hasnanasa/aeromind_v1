
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import random
import joblib
import os

def run_prediction_agent():
    print("--- [AGENT DE PRÉDICTION] DÉMARRAGE ---")
    
    # 1. Chargement des données prétraitées
    print("Chargement des données propres (train_FD001_processed.csv)...")
    try:
        df = pd.read_csv('data/train_FD001_processed.csv')
    except FileNotFoundError:
        print("[ERREUR] Fichier introuvable. Avez-vous bien lancé cleaning.py ?")
        return

    # 2. Séparation des Features (X) et de la Cible (y)
    capteurs_utiles = [c for c in df.columns if c.startswith('s')]
    X = df[capteurs_utiles]
    y = df['RUL']

    # 3. Séparation Entraînement / Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Entraînement du modèle XGBoost
    print("Entraînement du modèle XGBoost...")
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,      
        learning_rate=0.1,     
        max_depth=5,           
        random_state=42,
        n_jobs=-1              
    )
    model.fit(X_train, y_train)
    # Créer un dossier 'models' s'il n'existe pas
    if not os.path.exists('models'):
        os.makedirs('models')
        
    # Sauvegarder le modèle
    model_path = 'models/xgb_rul_model.joblib'
    joblib.dump(model, model_path)
    print(f"💾 Modèle sauvegardé avec succès dans : {model_path}")
    # 5. Évaluation de l'IA
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    print("\n=============================================")
    print(f"✅ Modèle entraîné ! Erreur moyenne (RMSE) : {rmse:.2f} cycles.")
    print("=============================================\n")

    # 6. SIMULATION : RECHERCHE D'UN MOTEUR CRITIQUE
    print("--- SIMULATION : LECTURE D'UN MOTEUR EN DIRECT ---")
    
    # ⚠️ C'EST ICI QUE CA CHANGE : On cherche un moteur avec moins de 50 cycles restants
    moteurs_critiques = y_test[y_test < 50].index
    
    if len(moteurs_critiques) > 0:
        # On prend l'index du premier moteur critique trouvé
        sample_idx = moteurs_critiques[0] 
    else:
        # Au cas où, on prend au hasard
        sample_idx = y_test.index[0]
    
    # On utilise .loc pour cibler la bonne ligne par son index
    sample = X_test.loc[[sample_idx]]
    rul_reel = y_test.loc[sample_idx]

    # L'IA fait sa prédiction
    rul_predit = model.predict(sample)[0]

    # Affichage des données lues
    print(f"Données capteurs lues : Temp(s4)={sample['s4'].values[0]:.3f}, Pression(s11)={sample['s11'].values[0]:.3f}...")
    print(f"🔮 Prédiction de l'IA : Il reste {int(rul_predit)} cycles de vol avant la panne.")
    print(f"   (Valeur réelle cachée dans le dataset : {int(rul_reel)} cycles)")

    # 7. DÉCLENCHEMENT DE L'ALERTE
    if rul_predit < 50:
        fault_code = "BLEED_FAULT_99"
        print(f"\n⚠️ ALERTE CRITIQUE : Durée de vie < 50 cycles !")
        print(f"🚨 Génération du code défaut : {fault_code}")
        print("-> Envoi du code défaut au système Multi-Agent (Neo4j + RAG) pour vérification...")
    else:
        print("\n✅ Moteur en bonne santé. Aucune action de maintenance requise.")

if __name__ == "__main__":
    run_prediction_agent()