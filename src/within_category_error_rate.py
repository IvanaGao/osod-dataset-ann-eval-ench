import json
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pycocotools.coco import COCO
import os
import time
from collections import Counter

from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained('/your_path/GQA/bge-large-en')
model = AutoModel.from_pretrained('/your_path/GQA/bge-large-en')


if __name__ == '__main__':

    sample_num = 3000
    # anno_file = "/your_path/GQA/final_result/anno_final_4.json"
    anno_file = "/your_path/anno_final_5.json"
    object_365_anno = '/your_path/datasets/grounding_pretrain/objects365_v1/Objects365_v1/annotations/objects365_train.json'
    flicrk_30k = '/your_path/datasets/grounding_pretrain/flickr30k/flickr30k_images/annotations/instances_train_coco_rec.json'
    vg_train = '/your_path/datasets/grounding_pretrain/vg/annotations/instances_train_coco_rec_nms0.7_region.json'
    v3det = '/your_path/datasets/grounding_pretrain/v3det/annotations/v3det_2023_v1_train_allvalid.json'
    grit = '/your_path/datasets/grounding_pretrain/real_grit/annotations/instances_train_nc_1m_coco_rec.json'
    coco_val = '/your_path/datasets/grounding_pretrain/coco/annotations/instances_val2017.json'
    # anno_file_1 = "/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec.json"
    image_path = '/your_path/datasets/grounding_pretrain/gqa/images/'
    # image_path = '/your_path/datasets/grounding_pretrain/objects365_v1/Objects365_v1/train/'
    save_path = f'/your_path/GQA/saved_images/{time.time()}/'  # 保存标注图片的目录
    # image_path = '/your_path/datasets/grounding_pretrain/flickr30k/flickr30k_images/train/'
    # image_path = '/your_path/datasets/grounding_pretrain/vg/images/'
    # image_path = '/your_path/datasets/grounding_pretrain/v3det/'
    # image_path = '/your_path/datasets/grounding_pretrain/real_grit/'
    gqa_path = '/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec.json'
    file_path = '/your_path/GQA/merged.json'
    # image_path = "/your_path/datasets/grounding_pretrain/coco/val2017/"

    with open(file_path,'r',encoding='utf-8') as r:
        result_list = json.load(r)
        look_up2 = {item['id']: item for item in result_list}

    # 确保保存目录存在
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # 读取图像标注文件并转换格式
    coco_api = COCO(gqa_path)
    # coco_api_1 = COCO(anno_file_1)
    image_ids = coco_api.getImgIds()
    # image_ids_1 = coco_api_1.getImgIds()
    # 获取所有图像
    images = coco_api.imgs
    annos = coco_api.anns
    cat = coco_api.cats
    # images1 = coco_api_1.imgs

    sum1 = 0
    cou = 0
    for i in range(sample_num):
        idx = random.choice(image_ids)
        image = images[idx]
        bboxes = coco_api.imgToAnns[image['id']]
        file_name = image['file_name']
        print(f"Processing: {file_name}")
        img = Image.open(image_path + file_name)
        fig, ax = plt.subplots(1, figsize=(10, 8))
        ax.imshow(img)
        caption = ""
        count= []
        for bbox in bboxes:
            # 从图像caption中提取label
            label = image['caption'][bbox['tokens_positive'][0][0]: bbox['tokens_positive'][-1][-1]]
            count.append(label)
        counter = Counter(count)
        for element, count in counter.items():
            print(f"{element} 出现了 {count} 次")
        classes = look_up2.get(str(idx))['classes']
        counter1 = Counter(classes)
        for element, count in counter1.items():
            print(f"{element} gd出现了------------- {count}--------- 次")

        for element in counter.keys():
            keys = counter.keys()
            sum1 += counter.get(element)
            if element in counter1.keys():

                if counter1.get(element)-counter.get(element) > 0:
                    cou = cou + (counter1.get(element)-counter.get(element))
    print(cou/sum1)

