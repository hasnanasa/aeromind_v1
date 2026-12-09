import pandas as pd
import joblib

def validate_ia_vs_physics(unit_id, cycle):
    print(f"\n--- [VALIDATION PHYSIQUE] Croisement IA (XGBoost) vs MATLAB/Octave ---")
    
    # 1. Prédiction de l'IA (Python)
    model = joblib.load('models/xgb_rul_model.joblib')
    df = pd.read_csv('data/train_FD001_processed.csv')
    capteurs_utiles = [c for c in df.columns if c.startswith('s')]
    
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles]
    
    if sample.empty:
        print("❌ Erreur : Données introuvables pour ce moteur/cycle.")
        return
        
    rul_ia = model.predict(sample)[0]
    print(f"🔮 L'IA (XGBoost) prédit une fin de vie à : {int(rul_ia)} cycles.")
    
    # 2. Lecture des données MATLAB/Octave (Physique)
    try:
        df_physique = pd.read_csv('physics_precooler_data.csv', header=None, names=['cycle', 'efficacite', 'perte_pression'])
        
        # On cherche quand l'efficacité descend sous 70%
        defaillance_physique = df_physique[df_physique['efficacite'] < 0.70]
        
        if not defaillance_physique.empty:
            cycle_defaillance = int(defaillance_physique.iloc[0]['cycle'])
            print(f"🔬 MATLAB/Octave (Physique) calcule une défaillance à : {cycle_defaillance} cycles.")
            
            # 3. Comparaison
            ecart = abs(rul_ia - cycle_defaillance)
            print(f"📏 Écart entre l'IA et la Physique : {ecart} cycles.")
            
            if ecart <= 15: # Tolérance de 15 cycles
                print(f"✅ VALIDATION RÉUSSIE : L'IA respecte la physique.")
            else:
                print(f"❌ ALERTE : Écart critique ! L'IA hallucine, la physique dit non.")
        else:
            print("✅ Le modèle physique ne prévoit pas de défaillance.")
            
    except FileNotFoundError:
        print("⚠️ Fichier physique introuvable. Avez-vous bien exécuté le script Octave/MATLAB ?")

if __name__ == "__main__":
    # On teste sur le moteur 1, au cycle 180 (pour voir si l'IA et la physique sont d'accord)
    validate_ia_vs_physics(unit_id=1, cycle=180)