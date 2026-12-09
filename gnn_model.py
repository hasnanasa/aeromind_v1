import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import math

# ==========================================
# 1. GÉOMÉTRIE (Haversine)
# ==========================================
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def compute_flight_time(city1, city2, speed_kmh=800):
    dist = haversine_distance(city1['lat'], city1['lon'], city2['lat'], city2['lon'])
    return dist / speed_kmh

# ==========================================
# 2. LE RÉSEAU (GAT + GRU)
# ==========================================
class FleetGAT(torch.nn.Module):
    def __init__(self, node_features=3, edge_features=1, hidden_dim=64):
        super(FleetGAT, self).__init__()
        self.conv1 = GATConv(node_features, hidden_dim, edge_dim=edge_features)
        self.conv2 = GATConv(hidden_dim, hidden_dim, edge_dim=edge_features)
        self.gru = torch.nn.GRUCell(hidden_dim, hidden_dim)
        self.policy_head = torch.nn.Linear(hidden_dim * 2, 1)

    def forward(self, x, edge_index, edge_attr, current_node, hidden_state, mask):
        x = self.conv1(x, edge_index, edge_attr)
        x = F.relu(x)
        x = self.conv2(x, edge_index, edge_attr)
        x = F.relu(x)
        
        context = x[current_node].unsqueeze(0) 
        hidden_state = self.gru(context, hidden_state)
        
        hidden_expanded = hidden_state.expand(x.size(0), -1)
        combined = torch.cat([x, hidden_expanded], dim=1)
        logits = self.policy_head(combined).squeeze(-1)
        
        logits = logits + mask
        return F.softmax(logits, dim=0), hidden_state

# ==========================================
# 3. LE MOTEUR D'INFÉRENCE (Utilisé par le Dashboard)
# ==========================================
class NeuralRoutingEngine:
    def __init__(self):
        self.model = FleetGAT()
        try:
            # Chargement des poids (le chemin vers le modèle 10 villes)
            self.model.load_state_dict(torch.load("models/gnn_routing_10.pth", weights_only=True))
            print("✅ Modèle GNN (GAT+GRU) chargé avec succès !")
        except Exception as e:
            print(f"⚠️ Aucun modèle trouvé. {e}")
        self.model.eval()

    def solve(self, cities):
        N = len(cities)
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

        path = []
        current_node = 0
        visited = set([current_node])
        hidden_state = torch.zeros(1, 64) # 64 = hidden_dim du FleetGAT
        
        with torch.no_grad():
            for _ in range(N - 1):
                mask = torch.zeros(N, dtype=torch.float)
                for v in visited:
                    mask[v] = -1e9
                    
                probabilities, hidden_state = self.model(x, edge_index, edge_attr, current_node, hidden_state, mask)
                next_node = torch.argmax(probabilities).item()
                
                path.append((current_node, next_node))
                visited.add(next_node)
                current_node = next_node

        return path, probabilities