import os,random
import sys,json
import matplotlib.patches as patches
from PIL import Image
from pycocotools.coco import COCO
from transformers import AutoTokenizer, AutoModel
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pycocotools.coco import COCO
import torch
import numpy as np
tokenizer = AutoTokenizer.from_pretrained('/your_path/GQA/bge-large-en')
model = AutoModel.from_pretrained('/your_path/GQA/bge-large-en')
standard_grounding_x = '/media/vdc/Resources/grounding-dino/visual_origin/final_result/output_037_nms_040_090.json'

# file_path1 = '/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec.json'
file_path1 = '/your_path/GQA/final_result/gqa_refcoco_anno/gqa_rec.json'
file_path1 = '/your_path/GQA/final_result/gqa_refcoco_anno/refcoco_rec.json'
# file_path1 = '/your_path/datasets/grounding_pretrain/refc/refcoco/annotations/instances_train_coco_rec.json'

# file_path2 = '/your_path/GQA/merged.json'
file_path2 = '/your_path/GQA/final_result/gqa_refcoco_anno/refcoco_nms_filter.json'
# file_path3 = '/your_path/uploads/jsonfile/instances_train_coco_rec.json'

def get_similarity(classa,classb):

    # Sentences we want sentence embeddings for
    sentences = [classa, classb]

    # Load model from HuggingFace Hub

    model.eval()

    # Tokenize sentences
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
    return similarity

def filter_confidence_threshold(thre=0.55, file_path=file_path2):
    with open(file_path,'r',encoding='utf-8') as r:
        result_list = json.load(r)
    result = []


    for item in result_list:
        unit = {}
        scores = item['scores']
        boxes = [item['boxes'][i] for i,score in enumerate(scores) if score > thre]
        classes = [item['classes'][i] for i,score in enumerate(scores) if score > thre]
        scoress = [item['scores'][i] for i,score in enumerate(scores) if score > thre]

        unit['image_name'] = item['image_name']
        unit['boxes'] = boxes
        unit['classes'] = classes
        unit['scores'] = scoress
        unit['id'] = item['id']
        result.append(unit)


    with open('filter.json','w',encoding='utf-8',) as w:
        json.dump(result, w,ensure_ascii=False,indent=3)


def convert_xywh_to_xyxy(box):
    """
    将一个 x,y,w,h 格式的框转换为 x1, y1, x2, y2 格式

    参数:
      box: [x, y, w, h]

    返回:
      [x1, y1, x2, y2]
    """
    x, y, w, h = box
    return [x, y, x + w, y + h]

def find_boxes_by_image_name(result_list,image_name):
    for item in result_list:
        aa = item['image_name'].split('/')[-1]
        if image_name == aa:
            return item['boxes'],item['classes']

def calculate_iou(box1, box2):
    """
    计算两个 bbox（xyxy格式）的 IoU

    参数:
      box1: [x1, y1, x2, y2] 第一个框的坐标
      box2: [x1, y1, x2, y2] 第二个框的坐标

    返回:
      IoU 值
    """
    x1, y1, x2, y2 = box1
    x1_, y1_, x2_, y2_ = box2

    # 计算两框交集区域的左上角和右下角坐标
    inter_x1 = max(x1, x1_)
    inter_y1 = max(y1, y1_)
    inter_x2 = min(x2, x2_)
    inter_y2 = min(y2, y2_)

    # 计算交集区域的宽度和高度
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)

    # 计算交集面积
    intersection = inter_width * inter_height

    # 计算各自面积
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2_ - x1_) * (y2_ - y1_)

    # 计算并集面积
    union = area1 + area2 - intersection

    if union == 0:
        return 0

    return intersection / union


def find_best_overlap(target_box, boxes_list, threshold=0.7):
    """
    在候选框列表中找到与目标框 IoU 重合度最高并且 IoU 大于给定门槛的框，且返回该候选框以及其在列表中的索引

    参数:
      target_box: [x1, y1, x2, y2] 目标框坐标
      boxes_list: 候选框坐标的列表，每个候选框的格式为 [x1, y1, x2, y2]
      threshold: 重合度门槛，默认 0.7

    返回:
      (最优候选框, 最优框的索引)
      如果没有候选框的 IoU 大于阈值，则返回 (None, -1)
    """
    best_box = None
    best_index = -1
    best_iou = 0

    for idx, box in enumerate(boxes_list):
        iou = calculate_iou(convert_xywh_to_xyxy(target_box), box)
        if iou > best_iou:
            best_iou = iou
            best_box = box
            best_index = idx

    if best_iou > threshold:
        return best_box, best_index
    else:
        return None, -1




if __name__ == "__main__":
    filter_confidence_threshold()

    with open(file_path1, 'r', encoding='utf-8') as file1:
        data_dict = json.load(file1)
        look_up1 = {item['id']: item for item in data_dict['images']}

    with open('filter.json', 'r', encoding='utf-8') as file2:
        data_list = json.load(file2)
        look_up2 = {item['id']: item for item in data_list}
    # 读取图像标注文件并转换格式
    sample_num = 4500
    coco_api = COCO(file_path1)
    image_ids = coco_api.getImgIds()
    # 获取所有图像
    result_collect_box = []
    result_collect_label = []
    result_collect_idx = []
    images = coco_api.imgs
    num = 0
    count = 0
    i = 0
    for _ in range(sample_num):
        idx = random.choice(image_ids)

        image = images[idx]
        bboxes = coco_api.imgToAnns[image['id']]
        file_name = image['file_name']
        # st_list = look_up2.get(str(idx))['boxes']
        try:
            st_list = look_up2.get(idx)['boxes']
        except TypeError as e:
            print(look_up2.get(idx))
            continue
        print(i)
        for bbox in bboxes:
            num = num + 1
            label = ''
            for item in bbox['tokens_positive']:
                label += image['caption'][item[0]: item[-1]] + ' '
            label = label[:-1]
            best_box,index = find_best_overlap(bbox['bbox'], st_list, threshold=0.85)

            if index != -1:

                # if get_similarity(look_up2.get(str(idx))['classes'][index],label) < 0.54:
                if get_similarity(look_up2.get(idx)['classes'][index],label) < 0.54:
                    count = count + 1
                    best_box = [best_box[0],best_box[1],best_box[2]-best_box[0],best_box[3]-best_box[1]]
                    result_collect_box.append([best_box, bbox['bbox']])
                    # result_collect_label.append([look_up2.get(str(idx))['classes'][index], label])
                    result_collect_label.append([look_up2.get(idx)['classes'][index], label])
                    result_collect_idx.append(str(idx))
        i = i + 1
    rate = count/num
    print(result_collect_box)
    print(result_collect_label)

    for boxs,labels, idx in zip(result_collect_box, result_collect_label,result_collect_idx):

        print(boxs)
        print(labels)
        for box,label in zip(boxs,labels):
            # 使用try...except实现控制逻辑合适吗
            try:
                img = Image.open(look_up2.get(idx)['image_name'])
            except TypeError as e:
                #为啥会既有int又有str
                if isinstance(idx, str):
                    idx = int(str)
                print(look_up2.get(idx))
            else:

                fig, ax = plt.subplots(1, figsize=(10, 8))
                ax.imshow(img)

                # 从图像caption中提取label
                # label = image['caption'][bbox['tokens_positive'][0][0]: bbox['tokens_positive'][-1][-1]]
            # caption = label
            # 对于object365和coco_val、v3det数据集用下面的
            # category_id = bbox['category_id']
            # cat_name = cat.get(category_id)
            # label = cat_name['name']
            # caption = caption + label + ". "
                x, y, w, h = box
                x1, y1, w, h = int(x), int(y), int(w), int(h)
                x1, y1, x2, y2 = x1, y1, x1 + w, y1 + h
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='g', facecolor='none')
                ax.add_patch(rect)
                plt.text(x1, y1 - 10, label, color='w', fontsize=8, backgroundcolor='black')

                plt.tight_layout()
                plt.title(label)
                plt.axis('off')
                plt.show()
                plt.close()

    print(count)
    print(num)
    print(rate)