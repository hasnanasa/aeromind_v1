import torch
import torch.nn.functional as F
from gnn_model import FleetGAT, compute_flight_time
import random
import os

# ==========================================
# GÉNÉRATEUR DE SCÉNARIOS ALÉATOIRES
# ==========================================
def generate_random_scenario(num_cities=5):
    cities = []
    # On place les villes dans une zone géographique (ex: Europe/Asie)
    for i in range(num_cities):
        cities.append({
            "nom": f"City_{i}",
            "lat": random.uniform(30, 60),
            "lon": random.uniform(-10, 140),
            "rul": random.uniform(5, 50) # RUL entre 5h et 50h
        })
    return cities

def build_graph(cities):
    N = len(cities)
    x = torch.tensor([[c['rul']/50.0, c['lat']/90.0, c['lon']/180.0] for c in cities], dtype=torch.float)
    edge_index, edge_attr = [], []
    for i in range(N):
        for j in range(N):
            if i != j:
                time = compute_flight_time(cities[i], cities[j])
                edge_index.append([i, j])
                edge_attr.append([time/24.0])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    return x, edge_index, edge_attr

# ==========================================
# ENTRAÎNEMENT RL (REINFORCE)
# ==========================================
def train_rl_true(episodes=5000):
    print("🚀 Début de l'entraînement RL pur (L'IA apprend par elle-même)...")
    model = FleetGAT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    
    best_reward = -float('inf')
    
    for episode in range(episodes):
        # 1. Générer un scénario ALÉATOIRE (que l'IA n'a jamais vu)
        cities = generate_random_scenario(5)
        x, edge_index, edge_attr = build_graph(cities)
        
        model.train()
        optimizer.zero_grad()
        
        current_node = 0
        visited = [current_node]
        log_probs = []
        total_time = 0
        penalty = 0
        
        # 2. L'IA prend ses décisions (Exploration)
        for step in range(len(cities) - 1):
            probabilities = model(x, edge_index, edge_attr)
            
            # Masque pour ne pas revisiter
            mask = torch.ones_like(probabilities) * -1e9
            for v in visited:
                mask[v] = 0
            masked_probs = probabilities + mask
            masked_probs = F.softmax(masked_probs, dim=0)
            
            dist = torch.distributions.Categorical(masked_probs)
            next_node = dist.sample()
            log_probs.append(dist.log_prob(next_node))
            visited.append(next_node.item())
            
            # Calcul du temps et pénalités
            t = compute_flight_time(cities[current_node], cities[next_node.item()])
            total_time += t + 2 # 2h de réparation
            
            if total_time > cities[next_node.item()]['rul']:
                penalty += 1000 # L'IA a raté la RUL
                
            current_node = next_node.item()
            
        # 3. Calcul de la récompense (Reward)
        # L'IA veut minimiser le temps et éviter les pénalités
        reward = -total_time - penalty
        
        # 4. Mise à jour des poids
        loss = 0
        for log_prob in log_probs:
            loss -= log_prob * (reward - best_reward) # Baseline pour stabiliser
            
        loss.backward()
        optimizer.step()
        
        # Suivi de l'apprentissage
        if reward > best_reward:
            best_reward = reward
            
        if (episode + 1) % 500 == 0:
            print(f"Épisode {episode+1}/{episodes} | Meilleur Reward : {best_reward:.1f} | Pénalités : {penalty}")
            
    if not os.path.exists('models'):
        os.makedirs('models')
    torch.save(model.state_dict(), "models/gnn_routing_rl.pth")
    print("✅ Modèle RL entraîné et sauvegardé (gnn_routing_rl.pth) !")

if __name__ == "__main__":
    train_rl_true()