import json
import random
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pycocotools.coco import COCO
import os
import numpy as np
import time
from collections import Counter
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained('/your_path/GQA/bge-large-en')
model = AutoModel.from_pretrained('/your_path/GQA/bge-large-en')

if __name__ == '__main__':

    model.eval()
    sample_num = 50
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
    len1 = 0
    len2 = 0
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
        # for element, count in counter.items():
        #     print(f"{element} 出现了 {count} 次")
        len1 += len(counter.keys())
        lili = list(counter.keys())
        li_re = []
        encoded_input = tokenizer(lili, padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            model_output = model(**encoded_input)
            # Perform pooling. In this case, cls pooling.
            sentence_embeddings = model_output[0][:, 0]
        sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        arr = np.asarray(sentence_embeddings)
        unique_words = []
        unique_embeddings = []

        for word, emb in zip(lili, sentence_embeddings):
            # encoded_input = tokenizer(word, padding=True, truncation=True, return_tensors='pt')
            # with torch.no_grad():
            #     model_output = model(**encoded_input)
            #     # Perform pooling. In this case, cls pooling.
            #     sentence_embeddings = model_output[0][:, 0]
            # word_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
            is_similar = False
            for unique_emb in unique_embeddings:
                # 计算当前单词与已确定单词的余弦相似度
                similarity = emb @ unique_emb.T
                if similarity >= 0.83:
                    is_similar = True
                    break
            if not is_similar:
                unique_words.append(word)
                unique_embeddings.append(emb)

        # li_re.append(lili[0])

        classes = look_up2.get(str(idx))['classes']
        counter1 = Counter(classes)
        lili1 = list(counter1.keys())
        if len(lili1) > 0:
            try:
                encoded_input1 = tokenizer(lili1, padding=True, truncation=True, return_tensors='pt')
            except IndexError as e:
                print(f"出现异常：{e}")
                print(lili1)

            with torch.no_grad():
                model_output1 = model(**encoded_input1)
                # Perform pooling. In this case, cls pooling.
                sentence_embeddings1 = model_output1[0][:, 0]
            sentence_embeddings1 = torch.nn.functional.normalize(sentence_embeddings1, p=2, dim=1)
            arr = np.asarray(sentence_embeddings1)
            unique_words1 = []
            unique_embeddings1 = []

            for word, emb in zip(lili1, sentence_embeddings1):
                # encoded_input = tokenizer(word, padding=True, truncation=True, return_tensors='pt')
                # with torch.no_grad():
                #     model_output = model(**encoded_input)
                #     # Perform pooling. In this case, cls pooling.
                #     sentence_embeddings = model_output[0][:, 0]
                # word_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
                is_similar = False
                for unique_emb in unique_embeddings1:
                    # 计算当前单词与已确定单词的余弦相似度
                    similarity = emb @ unique_emb.T
                    if similarity >= 0.83:
                        is_similar = True
                        break
                if not is_similar:
                    unique_words1.append(word)
                    unique_embeddings1.append(emb)

            for item in unique_words1:
                result = []
                for item1 in unique_words:
                    sentences = [item, item1]
                    encoded_input = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt')
                    # for s2p(short query to long passage) retrieval task, add an instruction to query (not add instruction for passages)
                    # encoded_input = tokenizer([instruction + q for q in queries], padding=True, truncation=True, return_tensors='pt')

                    # Compute token embeddings
                    with torch.no_grad():
                        model_output = model(**encoded_input)
                        # Perform pooling. In this case, cls pooling.
                        sentence_embeddings = model_output[0][:, 0]
                    # normalize embeddings
                    sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
                    arr = np.asarray(sentence_embeddings)
                    similarity = arr[0] @ arr[1].T
                    result.append(similarity)
                if not any(num > 0.95 for num in result):
                    cou += 1
                ## 需要对类别去重
    print(cou)
    print(len1)
    print(cou/len1)

