import pandas as pd
import networkx as nx
import torch
import json

def build_kg_from_rules(rules_csv_path, save_path='kg_data.json'):
    """
    从规则 CSV 构建知识图谱
    规则 CSV 格式：id, 边界，轮廓，钙化，回声，血流，birads
    """
    print("=" * 50)
    print("正在构建知识图谱...")
    print("=" * 50)
    
    df = pd.read_csv(rules_csv_path, encoding='utf-8')
    
    # 列定义
    feature_cols = ['边界', '轮廓', '钙化', '回声', '血流']
    label_col = 'birads'
    
    G = nx.Graph()
    feature_vocab = {}
    label_vocab = {}
    vocab_idx = 0
    
    # 1. 构建节点
    for _, row in df.iterrows():
        features = [str(row[col]) for col in feature_cols]
        label = str(row[label_col])
        
        for f in features:
            if f not in feature_vocab:
                feature_vocab[f] = vocab_idx
                G.add_node(f, type='feature')
                vocab_idx += 1
                
        if label not in label_vocab:
            label_vocab[label] = vocab_idx
            G.add_node(label, type='label')
            vocab_idx += 1
        
        # 2. 构建边
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                if not G.has_edge(features[i], features[j]):
                    G.add_edge(features[i], features[j], weight=1)
                else:
                    G[features[i]][features[j]]['weight'] += 1
                    
        for f in features:
            if not G.has_edge(f, label):
                G.add_edge(f, label, weight=1)
            else:
                G[f][label]['weight'] += 1
    
    # 3. 转换为 PyG 格式
    node_list = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    idx_to_node = {i: n for n, i in node_to_idx.items()}
    
    edge_index = []
    edge_weights = []
    for u, v, data in G.edges(data=True):
        edge_index.append([node_to_idx[u], node_to_idx[v]])
        edge_index.append([node_to_idx[v], node_to_idx[u]])
        edge_weights.append(data['weight'])
        edge_weights.append(data['weight'])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_weights = torch.tensor(edge_weights, dtype=torch.float)
    
    # 4. 保存
    kg_data = {
        'node_list': node_list,
        'node_to_idx': node_to_idx,
        'idx_to_node': idx_to_node,
        'feature_vocab': feature_vocab,
        'label_vocab': label_vocab,
        'edge_index': edge_index.tolist(),
        'edge_weights': edge_weights.tolist(),
        'num_nodes': len(node_list),
        'feature_cols': feature_cols,
        'label_col': label_col,
        'num_labels': len(label_vocab)
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(kg_data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 知识图谱构建完成")
    print(f"  - 节点数：{len(node_list)}")
    print(f"  - 边数：{len(edge_index[0])//2}")
    print(f"  - 特征词数：{len(feature_vocab)}")
    print(f"  - BIRADS 类别数：{len(label_vocab)}")
    print(f"  - 保存路径：{save_path}")
    print("=" * 50)
    
    return kg_data

if __name__ == '__main__':
    build_kg_from_rules('/data/.00HY/KG-MCL-BUS/kg.csv', '/data/.00HY/KG-MCL-BUS/kg_data.json')