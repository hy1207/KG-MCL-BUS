import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import os
import numpy as np
from torchvision import transforms

# ================= 本地模型路径配置 =================
HF_CACHE_DIR = '/data/.00HY/KG-MCL-BUS/hf_cache'
BERT_PATH = os.path.join(HF_CACHE_DIR, 'bert-base-chinese')
VIT_PATH = os.path.join(HF_CACHE_DIR, 'vit-base')

# 检查模型是否存在
if not os.path.exists(BERT_PATH):
    print(f"⚠️  警告：BERT 模型不存在：{BERT_PATH}")
    print("请先运行 download_models.py 下载模型")

# ================= 依赖检查 =================
try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    print("⚠️  警告：未安装 scipy")
    gaussian_filter = None

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    print("⚠️  警告：未安装 opencv-python")
    HAS_CV2 = False

# ================= 自定义增强类 =================
class SpeckleNoise(object):
    def __init__(self, var=0.1):
        self.var = var
    
    def __call__(self, img):
        img_np = np.array(img).astype(np.float32) / 255.0
        noise = np.random.normal(0, self.var, img_np.shape)
        noisy_img = img_np + img_np * noise
        noisy_img = np.clip(noisy_img, 0, 1)
        return Image.fromarray((noisy_img * 255).astype(np.uint8))


class ElasticDeformation(object):
    def __init__(self, alpha=30, sigma=4):
        self.alpha = alpha
        self.sigma = sigma
    
    def __call__(self, img):
        if not HAS_CV2 or gaussian_filter is None:
            return img
            
        try:
            img_np = np.array(img)
            h, w = img_np.shape[:2]
            
            dx = gaussian_filter((np.random.rand(h, w) * 2 - 1), self.sigma) * self.alpha
            dy = gaussian_filter((np.random.rand(h, w) * 2 - 1), self.sigma) * self.alpha
            
            x, y = np.meshgrid(np.arange(w), np.arange(h))
            map_x = np.array(x + dx, dtype=np.float32)
            map_y = np.array(y + dy, dtype=np.float32)
            
            if len(img_np.shape) == 3:
                res = np.zeros_like(img_np)
                for c in range(img_np.shape[2]):
                    res[:, :, c] = cv2.remap(img_np[:, :, c], map_x, map_y, 
                                           interpolation=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REFLECT_101)
                return Image.fromarray(res.astype(np.uint8))
            else:
                res = cv2.remap(img_np, map_x, map_y, 
                              interpolation=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)
                return Image.fromarray(res.astype(np.uint8))
        except Exception as e:
            return img


# ================= 变换函数 =================
def get_train_transforms(image_size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        ElasticDeformation(alpha=20, sigma=3), 
        SpeckleNoise(var=0.05),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_val_transforms(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


# ================= 数据集类 =================
class BreastUltrasoundCLIPDataset(Dataset):
    def __init__(self, csv_path, img_folder, max_length=64, is_train=True):
        self.df = pd.read_csv(csv_path, encoding='utf-8')
        self.img_folder = img_folder
        self.max_length = max_length
        self.is_train = is_train
        
        # ================= 使用本地模型 =================
        from transformers import BertTokenizer
        self.tokenizer = BertTokenizer.from_pretrained(BERT_PATH, local_files_only=True)
        # ==============================================
        
        # 列定义
        self.cols = self.df.columns.tolist()
        self.id_col = self.cols[0]
        self.feature_cols = self.cols[1:6]
        self.label_col = self.cols[6]
        
        # 初始化变换
        if is_train:
            self.transform = get_train_transforms()
        else:
            self.transform = get_val_transforms()
        
        print(f"[Dataset] 模式：{'训练' if is_train else '验证'}, 样本数：{len(self.df)}")
        print(f"[Dataset] BERT 路径：{BERT_PATH}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = str(row[self.id_col]).strip()
        
        # 1. 加载图像
        image = self._load_image(img_id)
        
        # 2. 应用变换
        try:
            image = self.transform(image)
        except Exception as e:
            print(f"⚠️  图像增强错误 {img_id}: {e}")
            fallback_transform = get_val_transforms()
            image = fallback_transform(image)
        
        # 3. 构建文本
        text_features = [str(row[col]).strip() for col in self.feature_cols]
        text_str = " ".join(text_features)
        
        # 4. 文本编码
        text_enc = self.tokenizer(
            text_str,
            padding='max_length',
            max_length=self.max_length,
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'image': image,
            'input_ids': text_enc['input_ids'].squeeze(0),
            'attention_mask': text_enc['attention_mask'].squeeze(0),
            'text_str': text_str,
            'feature_list': text_features,
            'label': str(row[self.label_col]).strip(),
            'img_id': img_id
        }
    
    def _load_image(self, img_id):
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.PNG']
        for ext in extensions:
            img_path = os.path.join(self.img_folder, img_id + ext)
            if os.path.exists(img_path):
                try:
                    return Image.open(img_path).convert('RGB')
                except:
                    pass
        return Image.new('RGB', (224, 224), color='black')