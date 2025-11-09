import os
import json
import shutil
import random
from pathlib import Path


def create_mini_test_set(
        annotation_file="/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec.json",
        image_dir="/your_path/datasets/grounding_pretrain/gqa/images/",
        output_dir="/your_path/code/pythonProject14/datasets/grounding_pretrain_mini",
        num_samples=100  # 测试集大小，可以根据需要调整
):
    # 创建输出目录结构
    output_annotation_dir = os.path.join(output_dir, "annotations")
    output_image_dir = os.path.join(output_dir, "images")
    os.makedirs(output_annotation_dir, exist_ok=True)
    os.makedirs(output_image_dir, exist_ok=True)

    print(f"正在读取标注文件: {annotation_file}")
    # 读取原始标注文件
    with open(annotation_file, 'r') as f:
        data = json.load(f)

    # 构造 mini 数据集，同时保留原始文件中的 info, licenses, categories 字段（如果存在）
    mini_data = {}
    for key in ["info", "licenses", "categories"]:
        if key in data:
            mini_data[key] = data[key]

    # 初始化 images 和 annotations 为列表
    mini_data["images"] = []
    mini_data["annotations"] = []

    # data["images"] 是一个列表，提取所有图像的 id
    all_image_ids = [img['id'] for img in data['images']]
    selected_image_ids = random.sample(all_image_ids, min(num_samples, len(all_image_ids)))

    # 将图像列表转换为以 id 为键的字典，便于后续查找
    images_dict = {img['id']: img for img in data['images']}

    print(f"正在处理标注数据...")
    # 添加选中图像的标注信息
    for img_id in selected_image_ids:
        mini_data["images"].append(images_dict[img_id])

    # 添加对应的标注信息，annotations 也是列表
    for ann in data["annotations"]:
        if ann["image_id"] in selected_image_ids:
            mini_data["annotations"].append(ann)

    # 保存新的标注文件
    output_annotation_file = os.path.join(output_annotation_dir, "instances_mini_test.json")
    print(f"正在保存标注文件到: {output_annotation_file}")
    with open(output_annotation_file, 'w') as f:
        json.dump(mini_data, f, indent=2)

    # 复制图像文件
    print(f"正在复制图像文件...")
    copied_images = 0
    for img_id in selected_image_ids:
        img_info = images_dict[img_id]
        img_file = img_info.get("file_name")
        if img_file:
            src_path = os.path.join(image_dir, img_file)
            dst_path = os.path.join(output_image_dir, img_file)
            # 确保目标目录存在
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            if os.path.exists(src_path):
                shutil.copy2(src_path, dst_path)
                copied_images += 1
                if copied_images % 10 == 0:
                    print(f"已复制 {copied_images} 个图像...")
            else:
                print(f"警告: 图像文件不存在: {src_path}")

    print(f"\n创建小型测试集完成!")
    print(f"- 选择了 {len(selected_image_ids)} 个图像")
    print(f"- 复制了 {copied_images} 个图像文件")
    print(f"- 包含 {len(mini_data['annotations'])} 条标注")
    print(f"- 标注文件保存至: {output_annotation_file}")
    print(f"- 图像文件保存至: {output_image_dir}")


if __name__ == "__main__":
    # 定义输入和输出路径
    src_annotation_file = "/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec.json"
    src_image_dir = "/your_path/datasets/grounding_pretrain/gqa/images/"
    dst_dir = "/your_path/code/pythonProject14/datasets/grounding_pretrain_mini"

    # 创建迷你测试集
    create_mini_test_set(
        annotation_file=src_annotation_file,
        image_dir=src_image_dir,
        output_dir=dst_dir,
        num_samples=100  # 可以调整样本数量
    )
