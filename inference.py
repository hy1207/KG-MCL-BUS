import torch
import pandas as pd
import os
import json
import numpy as np
from PIL import Image
from torchvision import transforms

# ================= 本地模型路径配置 =================
HF_CACHE_DIR = '/data/.00HY//KG-MCL-BUS/hf_cache'
BERT_PATH = os.path.join(HF_CACHE_DIR, 'bert-base-chinese')
# ===================================================

from transformers import BertTokenizer
from models import ImageTextCLIP, KGGNNClassifier
import matplotlib.pyplot as plt

class BreastUltrasoundDiagnosisSystem:
    def __init__(self, clip_csv_path, clip_img_folder, kg_data_path, 
                 clip_weights_path, gnn_weights_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"系统初始化，使用设备：{self.device}")
        
        self.clip_csv_path = clip_csv_path
        self.clip_img_folder = clip_img_folder
        self.df = pd.read_csv(clip_csv_path, encoding='utf-8')
        
        with open(kg_data_path, 'r', encoding='utf-8') as f:
            self.kg_data = json.load(f)
        
        self.cols = self.df.columns.tolist()
        print(f"\n=== CSV 列名检测 ===")
        print(f"CSV 列名：{self.cols}")
        print(f"CSV 列数：{len(self.cols)}")
        
        # 自动检测列名
        kg_feature_cols = self.kg_data.get('feature_cols', [])
        kg_label_col = self.kg_data.get('label_col', '')
        
        if all(col in self.cols for col in kg_feature_cols):
            self.feature_cols = kg_feature_cols
            self.label_col = kg_label_col
            self.id_col = self.kg_data.get('id_col', self.cols[0])
            print("✓ 使用 KG 中保存的列名")
        else:
            print("⚠️  KG 列名与 CSV 不匹配，使用自动检测")
            self.id_col = self.cols[0]
            self.feature_cols = self.cols[1:6]
            self.label_col = self.cols[6] if len(self.cols) > 6 else self.cols[-1]
        
        print(f"\n最终列配置:")
        print(f"  ID 列：{self.id_col}")
        print(f"  特征列：{self.feature_cols}")
        print(f"  标签列：{self.label_col}")
        print("=" * 30 + "\n")
        
        # ================= 图像文件夹调试 =================
        print(f"\n=== 图像文件夹配置 ===")
        print(f"配置的图像文件夹：{clip_img_folder}")
        print(f"文件夹是否存在：{os.path.exists(clip_img_folder)}")
        if os.path.exists(clip_img_folder):
            files = os.listdir(clip_img_folder)
            print(f"文件夹内文件数：{len(files)}")
            if len(files) > 0:
                print(f"示例文件：{files[:5]}")
        else:
            print("⚠️  文件夹不存在！请检查路径")
        print("=" * 30 + "\n")
        # ================================================
        
        # 加载 CLIP 模型
        self.clip_model = ImageTextCLIP()
        self.clip_model.load_state_dict(torch.load(clip_weights_path, map_location=self.device))
        self.clip_model.to(self.device).eval()
        
        # 加载 GNN 模型
        gnn_checkpoint = torch.load(gnn_weights_path, map_location=self.device)
        self.gnn_model = KGGNNClassifier(
            num_nodes=self.kg_data['num_nodes'],
            num_classes=len(gnn_checkpoint['label_list'])
        )
        self.gnn_model.load_state_dict(gnn_checkpoint['model_state_dict'])
        self.gnn_model.to(self.device).eval()
        self.label_list = gnn_checkpoint['label_list']
        
        # 预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.tokenizer = BertTokenizer.from_pretrained(BERT_PATH, local_files_only=True)
        
        self._build_text_database()
        print("✓ 系统初始化完成")
    
    def _build_text_database(self):
        print("正在构建文本数据库...")
        texts = []
        self.db_img_ids = []
        
        for _, row in self.df.iterrows():
            t = " ".join([str(row[col]).strip() for col in self.feature_cols])
            texts.append(t)
            self.db_img_ids.append(str(row[self.id_col]).strip())
        
        enc = self.tokenizer(texts, padding=True, truncation=True, 
                            max_length=64, return_tensors='pt')
        
        with torch.no_grad():
            self.db_embeddings = self.clip_model.encode_text(
                enc['input_ids'].to(self.device),
                enc['attention_mask'].to(self.device)
            ).cpu().numpy()
        
        print(f"✓ 文本数据库构建完成，共 {len(texts)} 条记录")
    
    def generate_description(self, image_path):
        image = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            img_emb = self.clip_model.encode_image(img_tensor).cpu().numpy()
        
        similarities = np.dot(self.db_embeddings, img_emb.T).flatten()
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        best_row = self.df.iloc[best_idx]
        feature_list = [str(best_row[col]).strip() for col in self.feature_cols]
        desc_str = " ".join(feature_list)
        
        return {
            'feature_list': feature_list,
            'desc_str': desc_str,
            'best_idx': int(best_idx),
            'similarity_score': float(best_score),
            'matched_img_id': self.db_img_ids[best_idx]
        }
    
    def find_similar_images(self, feature_list, top_k=5):
        query_str = " ".join(feature_list)
        
        matches = []
        for idx, row in self.df.iterrows():
            row_features = [str(row[col]).strip() for col in self.feature_cols]
            row_str = " ".join(row_features)
            
            if row_str == query_str:
                score = 1.0
            else:
                match_count = sum(1 for a, b in zip(feature_list, row_features) if a == b)
                score = match_count / len(feature_list)
            
            if score > 0.6:
                img_id = str(row[self.id_col]).strip()
                img_path = self._find_image_path(img_id)
                
                # ========== 调试信息 ==========
                if img_path is None:
                    print(f"⚠️  未找到图像：{img_id}")
                # =============================
                
                matches.append({
                    'idx': idx,
                    'img_id': img_id,
                    'img_path': img_path,
                    'birads': str(row[self.label_col]).strip(),
                    'score': score,
                    'features': row_features
                })
        
        matches.sort(key=lambda x: x['score'], reverse=True)
        return matches[:top_k]
    
    def _find_image_path(self, img_id):
        """查找图像路径（增强版）"""
        # 可能的图像文件夹列表
        possible_folders = [
            self.clip_img_folder,
            '/data/.00HY//KG-MCL-BUS/data/images/',
            '/data/.00HY//KG-MCL-BUS/data/image/',
            '/data/.00HY//KG-MCL-BUS/images/',
            '/data/.00HY//KG-MCL-BUS/image/',
        ]
        
        # 可能的扩展名
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
        
        for folder in possible_folders:
            if not os.path.exists(folder):
                continue
            for ext in extensions:
                path = os.path.join(folder, img_id + ext)
                if os.path.exists(path):
                    return path
            # 也尝试在文件夹内搜索匹配的文件
            for file in os.listdir(folder):
                if file.startswith(img_id) and file.split('.')[-1].lower() in ['jpg', 'jpeg', 'png', 'bmp']:
                    return os.path.join(folder, file)
        
        return None
    
    def predict_birads(self, feature_list):
        node_to_idx = self.kg_data['node_to_idx']
        node_ids = []
        for f in feature_list:
            node_ids.append(node_to_idx.get(f.strip(), 0))
        
        node_ids_tensor = torch.tensor([node_ids], dtype=torch.long).to(self.device)
        edge_index = torch.tensor(self.kg_data['edge_index'], dtype=torch.long).to(self.device)
        
        with torch.no_grad():
            output = self.gnn_model(node_ids_tensor, edge_index)
            prob = torch.softmax(output, dim=1).cpu().numpy()[0]
            pred_idx = np.argmax(prob)
        
        birads = self.label_list[pred_idx]
        confidence = float(prob[pred_idx])
        
        return {
            'birads': birads,
            'confidence': confidence,
            'all_probs': prob.tolist()
        }
    
    def diagnose(self, image_path, top_k_similar=5):
        print("\n" + "=" * 60)
        print(f"开始诊断：{image_path}")
        print("=" * 60)
        
        desc_result = self.generate_description(image_path)
        print("\n📋 生成的特征描述：")
        for i, (col, feat) in enumerate(zip(self.feature_cols, desc_result['feature_list'])):
            print(f"   {i+1}. {col}: {feat}")
        print(f"   匹配相似度：{desc_result['similarity_score']:.4f}")
        
        similar_imgs = self.find_similar_images(desc_result['feature_list'], top_k_similar)
        print(f"\n🔍 找到 {len(similar_imgs)} 张相似图像：")
        for i, img in enumerate(similar_imgs):
            path_status = "✓" if img['img_path'] else "✗"
            print(f"   {i+1}. {path_status} ID: {img['img_id']}, BIRADS: {img['birads']}, 相似度：{img['score']:.2f}")
        
        birads_result = self.predict_birads(desc_result['feature_list'])
        print(f"\n🎯 GNN 预测 BIRADS 分级：{birads_result['birads']}")
        print(f"   置信度：{birads_result['confidence']:.4f}")
        
        print("\n" + "=" * 60)
        
        return {
            'image_path': image_path,
            'features': desc_result['feature_list'],
            'description': desc_result['desc_str'],
            'birads': birads_result['birads'],
            'confidence': birads_result['confidence'],
            'similar_images': similar_imgs
        }
    
    def show_comparison(self, input_path, result, num_show=3):
        plt.figure(figsize=(20, 5))
        
        # 输入图像
        plt.subplot(1, num_show + 1, 1)
        try:
            img = Image.open(input_path)
            plt.imshow(img, cmap='gray' if img.mode == 'L' else None)
            plt.title(f"输入图像\nBIRADS: {result['birads']}")
        except Exception as e:
            plt.text(0.5, 0.5, f'输入图像错误\n{str(e)}', ha='center', va='center')
        plt.axis('off')
        
        # 对比图像
        for i, sim_img in enumerate(result['similar_images'][:num_show]):
            plt.subplot(1, num_show + 1, i + 2)
            if sim_img['img_path'] and os.path.exists(sim_img['img_path']):
                try:
                    img = Image.open(sim_img['img_path'])
                    plt.imshow(img, cmap='gray' if img.mode == 'L' else None)
                    plt.title(f"对比 {i+1}\nID: {sim_img['img_id']}\nBIRADS: {sim_img['birads']}")
                except Exception as e:
                    plt.text(0.5, 0.5, f'图像加载错误\n{str(e)}', ha='center', va='center')
            else:
                error_msg = f'图像未找到\nID: {sim_img["img_id"]}\n搜索路径：{self.clip_img_folder}'
                plt.text(0.5, 0.5, error_msg, ha='center', va='center', fontsize=8)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('diagnosis_result.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ 对比图已保存至：diagnosis_result.png")
        plt.show()


def main():
    CLIP_CSV = '/data/.00HY//KG-MCL-BUS/data/txt.csv'
    CLIP_IMG_FOLDER = '/data/.00HY//KG-MCL-BUS/data/images'
    KG_DATA = '/data/.00HY//KG-MCL-BUS/kg_data.json'
    CLIP_WEIGHTS = '/data/.00HY//KG-MCL-BUS/weights/clip_weights.pth'
    GNN_WEIGHTS = '/data/.00HY//KG-MCL-BUS/weights/gnn_weights.pth'
    
    system = BreastUltrasoundDiagnosisSystem(
        clip_csv_path=CLIP_CSV,
        clip_img_folder=CLIP_IMG_FOLDER,
        kg_data_path=KG_DATA,
        clip_weights_path=CLIP_WEIGHTS,
        gnn_weights_path=GNN_WEIGHTS
    )
    
    test_image = '/data/.00HY//KG-MCL-BUS/test_sample01.png'
    
    if os.path.exists(test_image):
        result = system.diagnose(test_image, top_k_similar=5)
        system.show_comparison(test_image, result, num_show=3)
        
        with open('diagnosis_result.json', 'w', encoding='utf-8') as f:
            save_result = {k: v for k, v in result.items() if k != 'image_path'}
            json.dump(save_result, f, ensure_ascii=False, indent=2)
        print(f"\n✓ 诊断结果已保存至：diagnosis_result.json")
    else:
        print(f"⚠️  测试图像不存在：{test_image}")
        print("请修改 test_image 路径为您的实际图像路径")


if __name__ == '__main__':
    main()