from PIL import Image
import os
import re
import shutil
import subprocess

COCO_DATASETS_ROOT = '/your_path/object365_v1/'
IMAGE_SUBDIR = 'train'
TARGET_IMAGE_ID = '374872'  # 可替换成你要看的 ID

def find_image_path(root, subdir, target_id):
    dir_path = os.path.join(root, subdir)
    for f in os.listdir(dir_path):
        if f.lower().endswith('.jpg') and target_id in f:
            return os.path.join(dir_path, f)
    return None

def extract_image_id(filename):
    match = re.search(r'_(\d{12})\.jpg$', filename)
    return str(int(match.group(1))) if match else None

def main():
    img_path = find_image_path(COCO_DATASETS_ROOT, IMAGE_SUBDIR, TARGET_IMAGE_ID)
    if not img_path:
        print(f"❌ 未找到 ID 为 {TARGET_IMAGE_ID} 的图片。")
        return

    file_name = os.path.basename(img_path)
    image_id = extract_image_id(file_name) or '未知'
    print(f"✔ 展示图片: {file_name} | Image ID: {image_id}")

    try:
        img = Image.open(img_path)
        save_path = os.path.join(os.getcwd(), file_name)
        img.save(save_path)
        print(f"✔ 图片已复制到当前目录: {save_path}")

        # 用系统默认查看器打开（需要桌面环境）
        subprocess.run(['xdg-open', save_path], check=False)

    except Exception as e:
        print(f"❌ 处理图片失败: {e}")

if __name__ == '__main__':
    main()
