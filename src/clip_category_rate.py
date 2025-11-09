import json
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
from PIL import Image
from pycocotools.coco import COCO
import torch.nn.functional as F


model_name = "/workspace/clip-vit-large-patch14"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)
relabel_refcoco = '/your_path/anno_final_6.json'
object365 = '/your_path/datasets/grounding_pretrain/object365/Objects365/annotations/objects365v2_train_coco.json'
image_path = '/your_path/datasets/grounding_pretrain/object365/Objects365/train/'
image_path = '/workspace/refc/train2014/train2014/'
refcoco = '/workspace/refc/refcoco/annotations/instances_train_coco_rec.json'
image_path = '/your_path/gqa/images/images/'
gqa_nno = '/your_path/gqa/instances_train_coco_rec.json'
output_list = []
num= 0
count = 0
coco_api = COCO(gqa_nno)
# coco_api_1 = COCO(anno_file_1)
image_ids = coco_api.getImgIds()
# image_ids_1 = coco_api_1.getImgIds()
# 获取所有图像
images = coco_api.imgs
annos = coco_api.anns
cat = coco_api.cats
for idx in image_ids[2000:4000]:
    image = images[idx]
    bboxes = coco_api.imgToAnns[image['id']]

    try:
        classes = [image['caption'][bbox['tokens_positive'][0][0]: bbox['tokens_positive'][-1][-1]] for bbox in bboxes ]
        boxes = [item['bbox'] for item in bboxes]
    except IndexError as e:
        print(bboxes)
        continue

    file_name = image_path + image['file_name']
#Encode an image:
    for clas, box in zip(classes, boxes):
        img = Image.open(file_name)
        cropped_img = img.crop((box[0], box[1], box[0] + box[2], box[1] + box[3]))
        image_inputs = processor(images=cropped_img, return_tensors="pt")
        text_inputs = processor(text=[clas], return_tensors="pt")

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
        if similarity_score < 0.1:
            print(idx)
            print(f"图像和文本间的余弦相似度：{similarity_score:.4f}")
