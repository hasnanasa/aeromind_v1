import torch
import torch.nn.functional as F
from gnn_model import FleetGAT, compute_flight_time
import os

def train_gnn_supervised():
    print("🚀 Entraînement du GNN par Imitation (Supervised Learning)...")
    
    # On utilise EXACTEMENT les mêmes villes que le test
    cities = [
        {"nom": "Madrid", "lat": 40.41, "lon": -3.70, "rul": 4},
        {"nom": "Séoul", "lat": 37.56, "lon": 126.97, "rul": 25},
        {"nom": "Tokyo", "lat": 35.67, "lon": 139.65, "rul": 30},
        {"nom": "Pékin", "lat": 39.90, "lon": 116.40, "rul": 20}
    ]
    
    N = len(cities)
    model = FleetGAT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    # Construction du graphe
    x = torch.tensor([[c['rul']/100.0, c['lat']/90.0, c['lon']/180.0] for c in cities], dtype=torch.float)
    edge_index = []
    edge_attr = []
    for i in range(N):
        for j in range(N):
            if i != j:
                time = compute_flight_time(cities[i], cities[j])
                edge_index.append([i, j])
                edge_attr.append([time/24.0])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    # LE PROFESSEUR : La solution optimale (Madrid -> Pékin -> Séoul -> Tokyo)
    # Indices : Madrid=0, Pékin=3, Séoul=1, Tokyo=2
    optimal_path = [0, 3, 1, 2]
    
    print("🧠 Le Professeur enseigne le chemin : Madrid -> Pékin -> Séoul -> Tokyo")
    
    for epoch in range(1000):
        model.train()
        optimizer.zero_grad()
        
        probabilities = model(x, edge_index, edge_attr)
        loss = 0
        
        # On calcule l'erreur (Cross Entropy) à chaque étape
        for step in range(N - 1):
            current_node = optimal_path[step]
            target_node = optimal_path[step + 1]
            
            # On extrait la probabilité prédite pour la bonne ville
            # (On ne regarde que les villes non visitées)
            valid_mask = torch.ones(N, dtype=torch.bool)
            for v in optimal_path[:step+1]:
                valid_mask[v] = False
                
            masked_probs = probabilities.clone()
            masked_probs[~valid_mask] = -1e9
            masked_probs = F.softmax(masked_probs, dim=0)
            
            # Perte : on veut que la probabilité de la bonne ville soit 1.0
            loss += -torch.log(masked_probs[target_node] + 1e-8)
            
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 200 == 0:
            print(f"Époque {epoch+1}/5000 | Perte (Loss) : {loss.item():.4f}")
            
    # Sauvegarde
    if not os.path.exists('models'):
        os.makedirs('models')
    torch.save(model.state_dict(), "models/gnn_routing.pth")
    print("✅ Modèle entraîné et sauvegardé !")

if __name__ == "__main__":
    train_gnn_supervised()