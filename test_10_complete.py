import torch
import torch.nn.functional as F
from gnn_model import FleetGAT, compute_flight_time
import os

def run_ultimate_test():
    print("\n" + "="*70)
    print("🌍 TEST ULTIME : GAT + GRU SUR 10 VILLES MONDIALES")
    print("="*70)
    
    cities = [
        {"nom": "Casablanca", "lat": 33.57, "lon": -7.58, "rul": 5},
        {"nom": "Rabat", "lat": 34.02, "lon": -6.83, "rul": 8},
        {"nom": "Tanger", "lat": 35.75, "lon": -5.83, "rul": 10},
        {"nom": "Madrid", "lat": 40.41, "lon": -3.70, "rul": 12},
        {"nom": "Paris", "lat": 48.85, "lon": 2.35, "rul": 15},
        {"nom": "Berlin", "lat": 52.52, "lon": 13.40, "rul": 20},
        {"nom": "Washington", "lat": 38.90, "lon": -77.03, "rul": 35},
        {"nom": "Pékin", "lat": 39.90, "lon": 116.40, "rul": 55},
        {"nom": "Séoul", "lat": 37.56, "lon": 126.97, "rul": 60},
        {"nom": "Tokyo", "lat": 35.67, "lon": 139.65, "rul": 65}
    ]
    N = len(cities)

    # Construction du graphe
    x = torch.tensor([[c['rul']/100.0, c['lat']/90.0, c['lon']/180.0] for c in cities], dtype=torch.float)
    edge_index, edge_attr = [], []
    for i in range(N):
        for j in range(N):
            if i != j:
                time = compute_flight_time(cities[i], cities[j])
                edge_index.append([i, j])
                edge_attr.append([time/24.0])
                
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    # ==========================================
    # ENTRAÎNEMENT
    # ==========================================
    print("\n🧠 Phase 1 : Entraînement du GAT+GRU...")
    model = FleetGAT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    
    optimal_path = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    
    for epoch in range(3000):
        model.train()
        optimizer.zero_grad()
        loss = 0
        
        # 🚨 CORRECTION : L'état GRU est initialisé UNE SEULE FOIS par épisode
        hidden_state = torch.zeros(1, 64)
        
        for step in range(N - 1):
            current_node = optimal_path[step]
            target_node = optimal_path[step + 1]
            
            # 🚨 CORRECTION : Le masque bloque les visitées (-1e9) et laisse les autres à 0
            mask = torch.zeros(N, dtype=torch.float)
            for v in optimal_path[:step+1]:
                mask[v] = -1e9
                
            probabilities, hidden_state = model(x, edge_index, edge_attr, current_node, hidden_state, mask)
            loss += -torch.log(probabilities[target_node] + 1e-8)
            
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 500 == 0:
            print(f"   Époque {epoch+1}/3000 | Perte : {loss.item():.4f}")

    if not os.path.exists('models'):
        os.makedirs('models')
    torch.save(model.state_dict(), "models/gnn_routing_10.pth")
    print("✅ Modèle GAT+GRU sauvegardé !")

    # ==========================================
    # INFÉRENCE
    # ==========================================
    print("\n🚀 Phase 2 : Inférence et génération du plan de vol...")
    model.eval()
    
    path = []
    current_node = 0
    visited = set([current_node])
    total_time = 0
    hidden_state = torch.zeros(1, 64)
    
    with torch.no_grad():
        for _ in range(N - 1):
            mask = torch.zeros(N, dtype=torch.float)
            for v in visited:
                mask[v] = -1e9
                
            probabilities, hidden_state = model(x, edge_index, edge_attr, current_node, hidden_state, mask)
            next_node = torch.argmax(probabilities).item()
            
            t = compute_flight_time(cities[current_node], cities[next_node])
            total_time += t + 2
            
            path.append((current_node, next_node, t))
            visited.add(next_node)
            current_node = next_node

    # ==========================================
    # AFFICHAGE
    # ==========================================
        # ==========================================
    # AFFICHAGE (CORRIGÉ)
    # ==========================================
    print("\n" + "="*50)
    print("🏆 RAPPORT DE MISSION (GAT + GRU)")
    print("="*50)
    
    time_elapsed = 0
    avions_sauves = 0
    
    for step, (u, v, t) in enumerate(path):
        time_elapsed += t + 2
        city_dest = cities[v]
        
        if time_elapsed > city_dest['rul']:
            status = "❌ MORT"
        else:
            status = "✅ SAUVÉ"
            avions_sauves += 1
            
        print(f"Étape {step+1:<2} : {cities[u]['nom']:<12} -> {city_dest['nom']:<12} | Arrivée: T+{time_elapsed:.1f}h | RUL: {city_dest['rul']}h | {status}")
        
    print("-" * 50)
    print(f"Avions sauvés : {avions_sauves}/{N}")
    print(f"Temps total de mission : {time_elapsed:.1f}h")
    print("="*50)

if __name__ == "__main__":
    run_ultimate_test()