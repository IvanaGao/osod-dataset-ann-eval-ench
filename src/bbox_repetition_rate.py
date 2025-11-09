import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
def iou(box1, box2):
    """
    计算两个边界框的 IoU（Intersection over Union）。
    box: [x1, y1, x2, y2]
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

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


def nms_custom_threshold(boxes, scores, classes, iou_same=0.45, iou_diff=0.9):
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
    indices = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)

    keep = []
    while indices:
        # 取置信度最高的框
        current_idx = indices[0]
        keep.append(current_idx)
        # 从待处理索引列表中移除
        indices = indices[1:]

        new_indices = []
        for idx in indices:
            # 判断类别是否相同
            if classes[current_idx] == classes[idx]:
                threshold = iou_same
            else:
                threshold = iou_diff

            # 计算 IoU
            if iou(boxes[current_idx], boxes[idx]) < threshold:
                # IoU 小于阈值则保留
                new_indices.append(idx)

        indices = new_indices

    return keep


def main():
    # 假设输入数据为一个 JSON 文件，其中每个元素是一个检测结果字典
    file_path = '/your_path/GQA/merged.json'
    # file_path = '/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec_relabel_th042_nms040.json'
    with open(file_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)

    output_list = []
    num= 0
    count = 0
    for item in data_list[12000:22000]:
        boxes = item["boxes"]
        scores = item["scores"]
        classes = item["classes"]
        id = item['id']

        # 执行自定义阈值的 NMS
        keep_indices = nms_custom_threshold(boxes, scores, classes, iou_same=0.38, iou_diff=0.9)
        num = num + len(boxes)
        length = len(boxes) - len(keep_indices)
        if length > 0:
            img = Image.open(item['image_name'])
            fig, ax = plt.subplots(1, figsize=(10, 8))
            ax.imshow(img)
            for i,bbox in enumerate(boxes):

                x, y, w, h = bbox[0],bbox[1],bbox[2]-bbox[0],bbox[3]-bbox[1]
                x1, y1, w, h = int(x), int(y), int(w), int(h)
                x1, y1, x2, y2 = x1, y1, x1 + w, y1 + h
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='g', facecolor='none')
                ax.add_patch(rect)
                plt.text(x1, y1 - 10, classes[i], color='w', fontsize=8, backgroundcolor='black')

            plt.tight_layout()
            plt.title("gd--")
            plt.axis('off')
            plt.show()
            plt.close()
        count = count + length
    print(count)
    print(num)
    print(count/num)

    #     filtered_boxes = [boxes[i] for i in keep_indices]
    #     filtered_scores = [scores[i] for i in keep_indices]
    #     filtered_classes = [classes[i] for i in keep_indices]
    #
    #     # 重新构建字典并保存
    #     filtered_item = {
    #         "image_name": item["image_name"],
    #         "boxes": filtered_boxes,
    #         "scores": filtered_scores,
    #         "classes": filtered_classes,
    #         "id": id
    #     }
    #     output_list.append(filtered_item)
    #
    #     # 将结果写回新的 JSON 文件
    # with open("/your_path/gd2base_anns_gqa/042_3/output_part1_nms.json", "w", encoding="utf-8") as f:
    #     json.dump(output_list, f, ensure_ascii=False, indent=4)
    #
    # print("已完成自定义 NMS 处理，结果写入 output_nms.json")

if __name__ == "__main__":
    main()