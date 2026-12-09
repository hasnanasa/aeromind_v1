import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def clean_nasa_fd001():
    print("--- DÉBUT DU NETTOYAGE DU DATASET NASA FD001 ---")

    # 1. Définition des noms de colonnes (le fichier brut n'en a pas)
    cols = ['unit', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]

    # 2. Chargement des données brutes (on gère les espaces multiples)
    print("Chargement de data/train_FD001.txt...")
    try:
        df = pd.read_csv('data/train_FD001.txt', sep=r'\s+', header=None, names=cols)
    except FileNotFoundError:
        print("[ERREUR] Le fichier 'data/train_FD001.txt' est introuvable. Vérifiez le chemin.")
        return

    print(f"Données brutes : {df.shape[0]} lignes, {df.shape[1]} colonnes.")

    # 3. Calcul de la cible (RUL - Remaining Useful Life)
    print("Calcul de la durée de vie restante (RUL)...")
    max_cycle = df.groupby('unit')['cycle'].max().reset_index()
    max_cycle.columns = ['unit', 'max_cycle']
    df = df.merge(max_cycle, on='unit')
    df['RUL'] = df['max_cycle'] - df['cycle']

    # 4. Plafonnement de la RUL à 125 cycles (Standard C-MAPSS)
    # Au-delà de 125, le moteur est considéré comme "sain". Cela évite que l'IA apprenne du bruit.
    df['RUL'] = df['RUL'].clip(upper=125)
    print("RUL calculée et plafonnée à 125 cycles.")

    # 5. Suppression des capteurs inutiles (valeurs constantes dans FD001)
    capteurs_inutiles = ['s1', 's5', 's6', 's10', 's16', 's18', 's19']
    df = df.drop(columns=capteurs_inutiles)
    print(f"{len(capteurs_inutiles)} capteurs inutiles supprimés.")

    # 6. Normalisation (MinMax Scaler) des capteurs restants
    print("Normalisation des capteurs (valeurs entre 0 et 1)...")
    capteurs_utiles = [c for c in df.columns if c.startswith('s')]
    scaler = MinMaxScaler()
    df[capteurs_utiles] = scaler.fit_transform(df[capteurs_utiles])

    # 7. Sauvegarde du dataset propre
    # On supprime 'max_cycle' qui ne sert plus à rien pour l'entraînement
    df = df.drop(columns=['max_cycle'])
    output_path = 'data/train_FD001_processed.csv'
    df.to_csv(output_path, index=False)
    
    print(f"\n=== NETTOYAGE TERMINÉ ===")
    print(f"Fichier propre sauvegardé ici : {output_path}")
    print(f"Dimensions finales : {df.shape[0]} lignes, {df.shape[1]} colonnes prêtes pour XGBoost.")

if __name__ == "__main__":
    clean_nasa_fd001()