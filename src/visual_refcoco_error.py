import json
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pycocotools.coco import COCO
import tqdm


if __name__ == '__main__':

    sample_num = 16
    # anno_file = "/your_path/GQA/final_result/anno_final.json"
    image_path = '/your_path/datasets/grounding_pretrain/gqa/images/'
    anno_file = '/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec.json'
    # anno_file = '/your_path/refc/refcoco/annotations/instances_train_coco_rec.json'
    # anno_file = '/your_path/datasets/grounding_pretrain/refc/refcoco/annotations/instances_train_coco_rec.json'
    # anno_file = '/your_path/anno_final_6.json'
    # image_path = '/your_path/datasets/grounding_pretrain/refc/train2014/'

    # 读取图像标注文件并转换格式
    coco_api = COCO(anno_file)
    image_ids = coco_api.getImgIds()
    cc = coco_api.getAnnIds()
    # 获取所有图像
    images = coco_api.imgs

    for idx in image_ids[2000:5600]:

        # idx = random.choice(image_ids)
        image = images[idx]
        bboxes = coco_api.imgToAnns[image['id']]
        file_name = image['file_name']
        print(file_name)
        if len(bboxes) > 3:
            continue
        flag = 0
        for bbox in bboxes:
            label = image['caption'][bbox['tokens_positive'][0][0]: bbox['tokens_positive'][-1][-1]]
            if 'What' == label or "Who" == label or 'The picture' == label:
                flag = 1
                print('ok')
        if flag:

            img = Image.open(image_path + file_name)
            fig, ax = plt.subplots(1, figsize=(8, 6))
            ax.imshow(img)

            for bbox in bboxes:
                x, y, w, h = bbox['bbox']
                x1, y1, w, h = int(x), int(y), int(w), int(h)
                x1, y1, x2, y2 = x1, y1, x1 + w, y1 + h
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='g', facecolor='none')
                ax.add_patch(rect)
                plt.text(x1, y1 - 10, label, color='w', fontsize=8, backgroundcolor='black')
            plt.tight_layout()
            tt = str(idx)
            plt.title(tt)
            plt.axis('off')
            plt.show()
            plt.close()