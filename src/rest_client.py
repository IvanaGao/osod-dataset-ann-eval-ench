import json
import os
import random
import requests
import zipfile
from PIL import Image
from pycocotools.coco import COCO

def get_random_images(anno_dir,sample_count):
    """
    从指定目录中随机选择 sample_count 个图片文件名
    """
    # 列出目录下所有文件（可以增加过滤条件，仅抽取图片文件后缀如 .jpg, .png 等）
    # all_files = [f for f in os.listdir(image_dir) if os.path.isfile(os.path.join(image_dir, f))]

    # 过滤图片文件
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
    # image_files = [f for f in all_files if os.path.splitext(f)[1].lower() in image_extensions]
    coco_api = COCO(anno_dir)
    # coco_api_1 = COCO(anno_file_1)
    image_ids = coco_api.getImgIds()
    # image_ids_1 = coco_api_1.getImgIds()
    # 获取所有图像

    images = coco_api.imgs
    annos = coco_api.anns
    cat = coco_api.cats
    selected_files = set()
    idxs = random.sample(image_ids, sample_count)
    for idx in idxs:
        # idx = random.choice(image_ids)
        image = images[idx]
        bboxes = coco_api.imgToAnns[image['id']]
        file_name = image['file_name']
        selected_files.add(file_name)

    # if len(image_files) < sample_count:
    #     raise ValueError(f"图片数量不足，请至少有 {sample_count} 张图片")
    #
    # # 随机选择 sample_count 个文件（不重复）
    # selected_files = random.sample(image_files, sample_count)
    return selected_files, idxs


def create_zip_from_images(image_dir, image_list, zip_path):
    """
    将指定图片列表打包到一个zip文件中
    """
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for image_name in image_list:
            image_path = os.path.join(image_dir, image_name)
            # 将文件写入zip包中，arcname为在zip里的名称，仅保留文件名
            zipf.write(image_path, arcname=image_name)
    print(f"已创建ZIP包：{zip_path}")


def upload_zip(zip_path, upload_url):
    """
    将打包后的zip文件通过HTTP POST方式一次性上传
    """
    with open(zip_path, 'rb') as f:
        files = {'files1': f}  # 对应服务器上传接口中的字段名称，根据实际情况调整
        try:
            response = requests.post(upload_url, files=files)
            response.raise_for_status()
            print(f"上传成功：{zip_path} 响应状态码：{response.status_code}")
        except requests.RequestException as e:
            print(f"上传失败：{zip_path} 错误信息：{e}")

def upload_json(json_path, upload_url):
    """
    将打包后的zip文件通过HTTP POST方式一次性上传
    """
    with open(json_path, 'rb') as f:
        files = {'files2': f}  # 对应服务器上传接口中的字段名称，根据实际情况调整
        try:
            response = requests.post(upload_url, files=files)
            response.raise_for_status()
            print(f"上传成功：{json_path} 响应状态码：{response.status_code}")
        except requests.RequestException as e:
            print(f"上传失败：{json_path} 错误信息：{e}")


def main():
    # 本地图片存放目录
    anno_dir = '/your_path/datasets/grounding_pretrain/gqa/annotations/instances_train_coco_rec.json'
    image_dir = '/your_path/datasets/grounding_pretrain/gqa/images/'
    # ZIP包的存储路径（可以自定义位置和文件名）
    zip_path = '/your_path/sample_images.zip'

    # 上传接口，需替换成目标服务器真实的 URL
    upload_url = 'http://127.0.0.1:5003/upload'
    upload_url_list = 'http://127.0.0.1:5003/upload_list'

    # 要抽取的图片数量ll
    sample_count = 100

    # 获取随机图片列表
    selected_images,idxs = get_random_images(anno_dir, sample_count)

    # 创建zip包
    create_zip_from_images(image_dir, selected_images, zip_path)

    # 上传zip包
    upload_zip(zip_path, upload_url)
    # 上传json文件
    upload_json(anno_dir, upload_url)

    headers = {
        'Content-Type': 'application/json'
    }
    json_data = json.dumps(idxs)
    response = requests.post(upload_url_list, data=json_data, headers=headers)
    print("方法2状态码:", response.status_code)
    print("方法2返回内容:", response.text)

if __name__ == '__main__':
    main()