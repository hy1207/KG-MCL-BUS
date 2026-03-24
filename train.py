import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
import json

from dataset_clip import BreastUltrasoundCLIPDataset
from models import ImageTextCLIP, KGGNNClassifier
from build_kg import build_kg_from_rules

def train_clip_model(csv_path, img_folder, save_path='clip_weights.pth', 
                     epochs=30, batch_size=16, lr=1e-5):
    print("\n" + "=" * 50)
    print("开始训练对比学习模型 (CLIP)")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备：{device}")
    
    dataset = BreastUltrasoundCLIPDataset(csv_path, img_folder, is_train=True)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, 
                           num_workers=4, pin_memory=True)
    
    model = ImageTextCLIP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    model.train()
    best_loss = float('inf')
    
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            att_mask = batch['attention_mask'].to(device)
            
            optimizer.zero_grad()
            
            img_emb, txt_emb = model(images, input_ids, att_mask)
            loss = model.contrastive_loss(img_emb, txt_emb)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        scheduler.step()
        
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ 保存最佳权重 (Loss: {best_loss:.4f})")
    
    print(f"\n对比学习模型训练完成，权重保存至：{save_path}")
    print("=" * 50)
    return model


def train_gnn_model(kg_data_path, rules_csv_path, save_path='gnn_weights.pth',
                    epochs=100, lr=0.001):
    print("\n" + "=" * 50)
    print("开始训练 GNN 模型")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备：{device}")
    
    with open(kg_data_path, 'r', encoding='utf-8') as f:
        kg_data = json.load(f)
    
    import pandas as pd
    df = pd.read_csv(rules_csv_path, encoding='utf-8')
    feature_cols = kg_data['feature_cols']
    label_col = kg_data['label_col']
    node_to_idx = kg_data['node_to_idx']
    label_vocab = kg_data['label_vocab']
    
    X_nodes = []
    y_labels = []
    
    label_list = sorted(list(label_vocab.keys()))
    label_to_idx = {l: i for i, l in enumerate(label_list)}
    
    for _, row in df.iterrows():
        node_ids = []
        for col in feature_cols:
            val = str(row[col]).strip()
            node_ids.append(node_to_idx.get(val, 0))
        X_nodes.append(node_ids)
        
        birads = str(row[label_col]).strip()
        y_labels.append(label_to_idx.get(birads, 0))
    
    X_nodes = torch.tensor(X_nodes, dtype=torch.long).to(device)
    y_labels = torch.tensor(y_labels, dtype=torch.long).to(device)
    edge_index = torch.tensor(kg_data['edge_index'], dtype=torch.long).to(device)
    
    model = KGGNNClassifier(
        num_nodes=kg_data['num_nodes'],
        hidden_dim=128,
        num_classes=len(label_list)
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    best_acc = 0
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        output = model(X_nodes, edge_index)
        loss = criterion(output, y_labels)
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        pred = output.argmax(dim=1)
        acc = (pred == y_labels).float().mean().item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Loss: {loss.item():.4f} Acc: {acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'label_list': label_list,
                'kg_data_path': kg_data_path
            }, save_path)
    
    print(f"\nGNN 模型训练完成，最佳准确率：{best_acc:.4f}")
    print(f"权重保存至：{save_path}")
    print("=" * 50)
    
    return model, label_list


def main():
    CLIP_CSV = '/data/.00HY//KG-MCL-BUS/data/txt.csv'
    CLIP_IMG_FOLDER = '/data/.00HY//KG-MCL-BUS/data/image'
    GNN_RULES_CSV = '/data/.00HY//KG-MCL-BUS/kg_rules.csv'
    KG_SAVE_PATH = '/data/.00HY//KG-MCL-BUS/kg_data.json'
    CLIP_WEIGHTS = '/data/.00HY//KG-MCL-BUS/weights/clip_weights.pth'
    GNN_WEIGHTS = '/data/.00HY//KG-MCL-BUS/weights/gnn_weights.pth'
    
    os.makedirs('/data/.00HY//KG-MCL-BUS/weights', exist_ok=True)
    os.makedirs('/data/.00HY//KG-MCL-BUS/result', exist_ok=True)
    
    # 1. 构建知识图谱
    build_kg_from_rules(GNN_RULES_CSV, KG_SAVE_PATH)
    
    # 2. 训练对比学习模型
    train_clip_model(CLIP_CSV, CLIP_IMG_FOLDER, CLIP_WEIGHTS, epochs=200)
    
    # 3. 训练 GNN 模型
    train_gnn_model(KG_SAVE_PATH, GNN_RULES_CSV, GNN_WEIGHTS, epochs=10000)
    
    print("\n" + "🎉" * 25)
    print("所有模型训练完成！")
    print("🎉" * 25)


if __name__ == '__main__':
    main()