import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
import csv
import collections
import re
import requests
from bs4 import BeautifulSoup
import os
import uuid
import time



# =========================
# HELPER FUNCTIONS
# =========================

STOPWORDS = set([
    'and','or','of','the','a','in','to','is','it','on','with','for','an'
])

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def google_search_scrape(query):
    """Scrape Google search result snippet (may fail due to rate limits)."""
    try:
        url = "https://www.google.com/search?q=" + query.replace(" ", "+")
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=5)
        soup = BeautifulSoup(resp.text, "html.parser")
        # Attempt to find the specific snippet class (Google changes this often)
        snippet = soup.find("div", class_="BNeawe s3v9rd AP7Wnd")
        if snippet:
            return snippet.text.strip()
        snippets = soup.find_all("div", class_="BNeawe s3v9rd AP7Wnd")
        if len(snippets) > 1:
            return snippets[1].text.strip()
        return None
    except Exception as e:
        return None

def get_wikipedia_summary(title):
    """Fetch summary from Wikipedia API."""
    try:
        url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + requests.utils.quote(title)
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("extract", None)
        else:
            return None
    except Exception:
        return None

def get_external_info(disease):
    """Try Google first, fallback to Wikipedia."""
    info = google_search_scrape(f"{disease} symptoms and treatment")
    if info:
        return info
    wiki = get_wikipedia_summary(disease)
    return wiki if wiki else "No external info available."


# =========================
# CSV DATA LOADING (UPDATED)
# =========================

def load_data_from_csv(filepath="Final_Strict_Clean_Dataset.csv"):
    samples = []
    label_to_id = {}
    id_to_label = {}
    disease_lookup = {}
    all_symptom_text = []

    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found.")
        return [], {}, [], {}

    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.DictReader(f)
            counter = 0
            for row in reader:
                # 1. Extract Columns based on your new dataset
                disease = row.get('Disease', row.get('Name', '')).strip()
                symptoms = row.get('Symptoms', '').strip()
                treatments = row.get('Treatments', '').strip()
                causes = row.get('Causes', 'Etiology unknown').strip()
                precautions = row.get('Precautions', 'Consult doctor').strip()
                # Handle potential header typos like Nutrition_TiV
                nutrition = row.get('Nutrition_Tip', row.get('Nutrition_TiV', 'Balanced diet')).strip()

                if not disease or not symptoms:
                    continue

                # 2. Store in Dictionary for Lookup
                key = disease.lower()
                disease_lookup[key] = {
                    'name': disease,
                    'symptoms': symptoms,
                    'treatments': treatments,
                    'causes': causes,
                    'precautions': precautions,
                    'nutrition': nutrition
                }

                # 3. Prepare Data for AI Training
                if disease not in label_to_id:
                    label_to_id[disease] = counter
                    id_to_label[counter] = disease
                    counter += 1
                
                cleaned = clean_text(symptoms)
                samples.append((cleaned, label_to_id[disease]))
                all_symptom_text.append(cleaned)

    except Exception as e:
        print("CSV load error:", e)

    return samples, id_to_label, all_symptom_text, disease_lookup

# =========================
# KNOWLEDGE GRAPH BUILD
# =========================

def build_graph_from_data(all_symptom_text, top_k=50):
    word_counts = collections.Counter()
    for text in all_symptom_text:
        words = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
        word_counts.update(words)
    
    # If dataset is small, adjust top_k
    top_k = min(top_k, len(word_counts))
    if top_k == 0:
        return torch.eye(1), ["none"]

    common = word_counts.most_common(top_k)
    nodes = [w for w, _ in common]
    node_to_idx = {w: i for i, w in enumerate(nodes)}
    num_nodes = len(nodes)
    
    adj = torch.eye(num_nodes)
    for text in all_symptom_text:
        words = [w for w in text.split() if w in node_to_idx]
        for i in range(len(words)):
            for j in range(i+1, len(words)):
                u = node_to_idx[words[i]]
                v = node_to_idx[words[j]]
                adj[u, v] = adj[v, u] = 1
    
    # Normalize
    rowsum = torch.sum(adj, 1)
    d_inv_sqrt = torch.pow(rowsum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0
    norm_adj = torch.mm(torch.mm(torch.diag(d_inv_sqrt), adj), torch.diag(d_inv_sqrt))
    return norm_adj, nodes

# =========================
# GNN + LSTM MODEL
# =========================

class GraphConvolutionLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        return F.relu(torch.mm(adj, torch.mm(x, self.weight)))

class HybridHealthModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_graph_nodes, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.graph_node_embeds = nn.Parameter(torch.rand(num_graph_nodes, embed_dim))
        self.gnn1 = GraphConvolutionLayer(embed_dim, hidden_dim)
        self.gnn2 = GraphConvolutionLayer(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, text_indices, adj):
        emb = self.embedding(text_indices)
        _, (hidden, _) = self.lstm(emb)
        lstm_feat = hidden[-1]
        
        gnn_x = self.gnn1(self.graph_node_embeds, adj)
        gnn_x = self.gnn2(gnn_x, adj)
        graph_feat = torch.mean(gnn_x, dim=0).unsqueeze(0)
        
        # Ensure batch sizes match if processing single input
        if lstm_feat.shape[0] != graph_feat.shape[0]:
            graph_feat = graph_feat.repeat(lstm_feat.shape[0], 1)
            
        combined = torch.cat((lstm_feat, graph_feat), dim=1)
        return self.classifier(combined)

# =========================
# CHATBOT CLASS
# =========================

class MedicalChatbot:
    def __init__(self, csv_path="Final_Strict_Clean_Dataset.csv"):
        print("Initializing AI Engine...")
        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        
        # Load Data
        self.training_data, self.classes, all_text, self.disease_lookup = load_data_from_csv(csv_path)
        
        # Fallback if CSV is empty
        if not self.training_data:
            print("No data loaded. Using dummy data.")
            self.training_data = [("fever headache", 0)]
            self.classes = {0: "Unknown"}
            all_text = ["fever headache"]
            
        # Build Graph & Vocab
        self.adj_matrix, self.graph_nodes = build_graph_from_data(all_text, top_k=60)
        self._build_vocab(all_text)
        
        # Initialize Model
        self.model = HybridHealthModel(
            vocab_size=len(self.vocab),
            embed_dim=32,
            hidden_dim=64,
            num_graph_nodes=len(self.graph_nodes),
            num_classes=len(self.classes)
        )
        
        self._train_model()
        self.model.eval()
        print("AI Engine Ready.\n")

    def _build_vocab(self, all_text):
        idx = 2
        for t in all_text:
            for w in t.split():
                if w not in self.vocab:
                    self.vocab[w] = idx
                    idx += 1

    def _tokenize(self, text):
        cleaned = clean_text(text)
        idxs = [ self.vocab.get(w, 1) for w in cleaned.split() ]
        if not idxs:
            idxs = [0]
        return torch.tensor([idxs], dtype=torch.long)

    def _train_model(self):
        # Train on a subset for speed in this demo
        subset = self.training_data[:300] 
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.01)
        
        print(f"Training on {len(subset)} samples...")
        for epoch in range(3):
            total_loss = 0
            random.shuffle(subset)
            for text, label in subset:
                self.model.zero_grad()
                out = self.model(self._tokenize(text), self.adj_matrix)
                loss = criterion(out, torch.tensor([label]))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Epoch {epoch+1}/3: Loss {total_loss:.4f}")

    def format_response(self, info_dict, source="Database"):
        """Helper to format the output nicely."""
        return (
            f"**Condition:** {info_dict['name']}\n"
            f"**Symptoms:** {info_dict['symptoms']}\n"
            f"**Causes:** {info_dict['causes']}\n"
            f"**Treatments:** {info_dict['treatments']}\n"
            f"**Precautions:** {info_dict['precautions']}\n"
            f"**Nutrition:** {info_dict['nutrition']}\n"
            f"(Source: {source})"
        )

    def predict(self, text):
        clean_input = text.lower().strip()
        
        # 1️⃣ EXACT MATCH LOOKUP (Prioritize Database)
        # Check if user typed a disease name directly
        for name, info in self.disease_lookup.items():
            if name == clean_input or (len(clean_input) > 4 and name in clean_input):
                response = self.format_response(info, source="Local Database Record")
                
                # Optional: Append external info if desired
                # ext = get_external_info(info['name'])
                # response += f"\n\n*External Web Info:* {ext}"
                
                
                return response

        # 2️⃣ AI PREDICTION (Based on Symptoms)
        with torch.no_grad():
            out = self.model(self._tokenize(text), self.adj_matrix)
            probs = F.softmax(out, dim=1)
            conf, pred = torch.max(probs, dim=1)
            predicted_disease_name = self.classes.get(pred.item(), "Unknown")

        # Fetch details for the predicted disease
        if predicted_disease_name.lower() in self.disease_lookup:
            info = self.disease_lookup[predicted_disease_name.lower()]
            response = (
                f"Based on those symptoms, it might be:\n\n"
                f"{self.format_response(info, source=f'AI Prediction {conf.item():.2f}')}"
            )
        else:
            # Fallback if prediction is not in lookup (rare)
            response = f"Predicted: {predicted_disease_name} (Confidence: {conf.item():.2f}).\nNo detailed record found."

        
        return response

# =========================
# RUN
# =========================
if __name__ == "__main__":
    bot = MedicalChatbot()
    print("Start chatting (type 'quit' to exit).")
    while True:
        user = input("You: ")
        if user.lower() in ["quit", "exit"]:
            break
        reply = bot.predict(user)
        print("\nAI:", reply, "\n")