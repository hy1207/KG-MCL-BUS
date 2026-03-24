import torch
import os
import torch.nn as nn
import torch.nn.functional as F 

# ================= 本地模型路径 =================
HF_CACHE_DIR = '/data/.00HY/KG-MCL-BUS/hf_cache'
BERT_PATH = os.path.join(HF_CACHE_DIR, 'bert-base-chinese')
VIT_PATH = os.path.join(HF_CACHE_DIR, 'vit-base')
# ==============================================

from transformers import ViTModel, BertModel
import torch_geometric.nn as pyg_nn

class ImageTextCLIP(nn.Module):
    def __init__(self, img_model_name=VIT_PATH, 
                 txt_model_name=BERT_PATH,
                 embed_dim=512):
        super().__init__()
        
        # ================= 使用本地模型 =================
        self.img_encoder = ViTModel.from_pretrained(img_model_name, local_files_only=True)
        self.txt_encoder = BertModel.from_pretrained(txt_model_name, local_files_only=True)
        # ==============================================
        
        self.img_proj = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, embed_dim)
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, embed_dim)
        )
        
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)
    
    def encode_image(self, pixel_values):
        outputs = self.img_encoder(pixel_values=pixel_values)
        img_emb = outputs.last_hidden_state[:, 0, :]
        return nn.functional.normalize(self.img_proj(img_emb), dim=-1)
    
    def encode_text(self, input_ids, attention_mask):
        outputs = self.txt_encoder(input_ids=input_ids, attention_mask=attention_mask)
        txt_emb = outputs.last_hidden_state[:, 0, :]
        return nn.functional.normalize(self.txt_proj(txt_emb), dim=-1)
    
    def forward(self, images, input_ids, attention_mask):
        img_emb = self.encode_image(images)
        txt_emb = self.encode_text(input_ids, attention_mask)
        return img_emb, txt_emb
    
    def contrastive_loss(self, img_emb, txt_emb):
        batch_size = img_emb.shape[0]
        temperature = torch.clamp(self.temperature, min=0.01)
        
        logits_per_image = torch.matmul(img_emb, txt_emb.t()) / temperature
        logits_per_text = logits_per_image.t()
        
        labels = torch.arange(batch_size, device=img_emb.device)
        
        loss_i = nn.functional.cross_entropy(logits_per_image, labels)
        loss_t = nn.functional.cross_entropy(logits_per_text, labels)
        
        return (loss_i + loss_t) / 2

class KGGNNClassifier(nn.Module):
    def __init__(self, num_nodes, hidden_dim=128, num_classes=5, num_heads=4):
        super().__init__()
        
        self.node_emb = nn.Embedding(num_nodes, hidden_dim)
        self.gat1 = pyg_nn.GATConv(hidden_dim, hidden_dim, heads=num_heads, concat=True)
        self.gat2 = pyg_nn.GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False)
        
        self.bn1 = nn.BatchNorm1d(hidden_dim * num_heads)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, node_indices, edge_index):
        batch_size = node_indices.shape[0]
        device = node_indices.device
        
        x = self.node_emb(torch.arange(len(self.node_emb.weight)).to(device))
        
        x = self.gat1(x, edge_index)
        x = self.bn1(x)
        x = F.elu(x) 
        x = self.dropout(x)
        
        x = self.gat2(x, edge_index)
        x = self.bn2(x)
        x = F.elu(x)  
        
        feature_embs = x[node_indices]
        graph_emb = torch.mean(feature_embs, dim=1)
        
        return self.classifier(graph_emb)
    
   