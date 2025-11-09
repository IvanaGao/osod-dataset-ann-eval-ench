from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import torch.nn.functional as F
# 加载模型和处理器
# model_name = "openai/clip-vit-base-patch32"
model_name = "/workspace/clip-vit-large-patch14"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)

# 准备输入数据
# 使用一张网络图片，也可以换成本地图片（使用 Image.open）
image_url = "./images/1.jpg"
image = Image.open(image_url)

# 只使用一个文本描述
text = "a photo of a dog"


# 获取图像和文本的隐向量表示
image_inputs = processor(images=image, return_tensors="pt")
text_inputs = processor(text=[text], return_tensors="pt")

# 分别获取图像与文本的特征向量
with torch.no_grad():
    image_features = model.get_image_features(**image_inputs)
    text_features = model.get_text_features(**text_inputs)

# 归一化向量
image_features = F.normalize(image_features, dim=-1)
text_features = F.normalize(text_features, dim=-1)

# 计算余弦相似度
cosine_similarity = torch.matmul(image_features, text_features.T)
similarity_score = cosine_similarity.item()
print(f"图像和文本间的余弦相似度：{similarity_score:.4f}")