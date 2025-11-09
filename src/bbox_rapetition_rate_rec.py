import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pycocotools.coco import COCO
def iou(box1, box2):
    """
    计算两个边界框的 IoU（Intersection over Union）。
    box: [x1, y1, x2, y2]
    """
    x1_1, y1_1, x2_1, y2_1 = box1[0],box1[1],box1[0]+box1[2],box1[1]+box1[3]
    x1_2, y1_2, x2_2, y2_2 = box2[0],box2[1],box2[0]+box2[2],box2[1]+box2[3]

    # 计算交集区域坐标
    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)

    # 交集宽度和高度，若小于 0 则交集面积=0
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # 并集面积 = 各自面积之和 - 交集面积
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0.0
    return inter_area / union_area


def nms_custom_threshold(boxes,  classes, iou_same=0.45, iou_diff=0.9):
    """
    自定义非极大值抑制（NMS），对于同类框 IoU 阈值为 iou_same，跨类别框 IoU 阈值为 iou_diff。
    参数：
      boxes:   List[List[float]]，形如 [[x1, y1, x2, y2], ...]
      scores:  List[float]，与 boxes 对应的置信分数
      classes: List[str]，与 boxes 对应的类别
    返回：
      保留的索引列表
    """
    # 1. 根据 scores 从大到小对索引排序
    # indices = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    count = 0

    for i,item in enumerate(boxes[0:-1]):
        for j in range(i+1, len(boxes)):
            if classes[i] == classes[j]:
                threshold = iou_same
            else:
                threshold = iou_diff
            if iou(boxes[i], boxes[j])  > threshold:
                count = count + 1
    return count




def main():
    # 假设输入数据为一个 JSON 文件，其中每个元素是一个检测结果字典
    # file_path = '/your_path/GQA/merged.json'
    relabel_gqa_file_path = '/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec_relabel_th042_nms040.json'
    gqa_file_path = '/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec.json'
    refcoco = '/your_path/datasets/grounding_pretrain/refc/refcoco/annotations/instances_train_coco_rec.json'
    relabel_refcoco = '/your_path/anno_final_6.json'
    object365 = '/your_path/datasets/grounding_pretrain/object365/Objects365/annotations/objects365v2_train_coco.json'
    image_path = '/your_path/datasets/grounding_pretrain/object365/Objects365/train/'
    image_path = '/your_path/datasets/grounding_pretrain/gqa/images/'

    output_list = []
    num= 0
    count = 0
    coco_api = COCO(gqa_file_path)
    # coco_api_1 = COCO(anno_file_1)
    image_ids = coco_api.getImgIds()
    # image_ids_1 = coco_api_1.getImgIds()
    # 获取所有图像
    images = coco_api.imgs
    # annos = coco_api.anns
    # cat = coco_api.cats
    for idx in image_ids[20000:40000]:

        image = images[idx]
        bboxes = coco_api.imgToAnns[image['id']]

        try:
            classes = [image['caption'][bbox['tokens_positive'][0][0]: bbox['tokens_positive'][-1][-1]] for bbox in bboxes ]
            boxes = [item['bbox'] for item in bboxes]
        except IndexError as e:
            print(bboxes)
            continue

        file_name = image_path + image['file_name']

        length = nms_custom_threshold(boxes, classes, iou_same=0.50, iou_diff=0.9)
        num = num + len(boxes)
        # length = len(boxes) - len(keep_indices)
        if length >= 3:
            img = Image.open(file_name)
            fig, ax = plt.subplots(1, figsize=(10, 8))
            ax.imshow(img)
            for i, bbox in enumerate(boxes):
                x, y, w, h = bbox[0], bbox[1], bbox[2] , bbox[3]
                x1, y1, w, h = int(x), int(y), int(w), int(h)
                x1, y1, x2, y2 = x1, y1, x1 + w, y1 + h
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='g', facecolor='none')
                ax.add_patch(rect)
                plt.text(x1, y1 - 10, classes[i], color='w', fontsize=8, backgroundcolor='black')

            plt.tight_layout()
            plt.title(f"gd--{idx}---{length}")
            plt.axis('off')
            plt.show()
            plt.close()
            count = count + length
    print(count)
    print(num)
    print(count / num)


if __name__ == "__main__":
    main()