#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可视化前100张图片的检测/描述结果：
- 从 COCO 格式的 JSON 文件中读取 annotations（包含 bbox 和描述字段）。
- 在每张图片上画出每个 bbox，并用不同颜色标注对应的描述文本。
- 在图底部添加整张图的合成描述（将各框描述按句子拼接）。
- 保存可视化结果到指定输出文件夹，并在控制台打印每张图的描述信息。
"""

import os
import random
import textwrap
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pycocotools.coco import COCO

# ========== 配置区域 ==========
ANN_FILE = (
    "/your_path/code/pythonProject14/"
    "object365_v1/annotations/"
    "zp_objects365v1_sub1024_train_det_rec/"
    "data merge/merged0-569.json"
)
IMAGE_DIR = "/your_path/code/pythonProject14/object365_v1/train"
OUTPUT_DIR = (
    "/your_path/code/pythonProject14/"
    "object365_v1/annotations/"
    "zp_objects365v1_sub1024_train_det_rec/"
    "data merge/analysis_results"
)
NUM_IMAGES = 100  # 可视化前 N 张
DESCRIPTION_FIELD = "caption"  # 标注中用于描述的字段名，请根据实际 JSON 字段修改
RANDOM_SEED = 42
# ==============================

def visualize_coco(
    ann_file: str,
    image_dir: str,
    output_dir: str,
    num_images: int = 100,
    desc_field: str = "caption",
    random_seed: int = 42,
):
    # 初始化
    os.makedirs(output_dir, exist_ok=True)
    random.seed(random_seed)

    coco = COCO(ann_file)
    catid2name = {c["id"]: c["name"] for c in coco.dataset.get("categories", [])}

    img_ids = coco.getImgIds()
    img_ids = img_ids[: min(num_images, len(img_ids))]

    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        file_name = img_info["file_name"]
        img_path = os.path.join(image_dir, file_name)
        if not os.path.exists(img_path):
            print(f"[WARN] 图片不存在: {img_path}")
            continue

        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        if not anns:
            print(f"[WARN] 图片 {img_id} ({file_name}) 无标注")
            continue

        # 打开图片
        with Image.open(img_path) as im:
            im = im.convert("RGB")

        # 为每个框随机生成一种颜色
        colors = [ (random.random(), random.random(), random.random()) for _ in anns ]

        # 收集每个框的描述
        descs = []
        for ann in anns:
            d = ann.get(desc_field, "").strip()
            if not d:
                # 如果没有描述，回退到类别名
                d = catid2name.get(ann["category_id"], "object")
            descs.append(d)

        # 生成整张图的合成 caption
        # 在每条 desc 末尾加句号（如果不存在）
        sents = [ s if s.endswith('.') else s + '.' for s in descs ]
        full_caption = " ".join(sents)
        # 文本自动换行
        wrapped_caption = textwrap.fill(full_caption, width=80)

        # 绘图
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(im)
        ax.axis('off')

        # 画每个 bbox 和描述
        for i, ann in enumerate(anns):
            x, y, w, h = ann["bbox"]
            color = colors[i]
            rect = patches.Rectangle(
                (x, y), w, h,
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            txt = descs[i]
            # 文本位置：框上方或下方
            ty = y - 5 if y - 15 > 0 else y + 5
            ax.text(
                x, ty, txt,
                fontsize=9, color=color,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none')
            )

        # 在底部添加整张图的 caption
        plt.subplots_adjust(bottom=0.2)
        fig.text(
            0.5, 0.05, wrapped_caption,
            ha='center', va='bottom',
            fontsize=10,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')
        )

        # 保存结果
        save_path = os.path.join(output_dir, f"vis_{img_id}.jpg")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)

        # 打印控制台日志
        print(f"\n[Saved] {save_path}")
        print(f"Image {img_id} ({file_name})")
        print(f"Full Caption:\n  {full_caption}")
        print("Per-box Descriptions:")
        for idx, d in enumerate(descs, start=1):
            print(f"  [{idx}] {d}")

if __name__ == "__main__":
    visualize_coco(
        ann_file=ANN_FILE,
        image_dir=IMAGE_DIR,
        output_dir=OUTPUT_DIR,
        num_images=NUM_IMAGES,
        desc_field=DESCRIPTION_FIELD,
        random_seed=RANDOM_SEED
    )