import requests, json, re,ast,os
from pycocotools.coco import COCO
file_path1 = "/your_path/uploads/jsonfile/instances_train_coco_rec.json"
import zipfile

def unzip_file(zip_path, extract_to):
    """
    解压指定的ZIP文件到目标目录

    参数:
    zip_path: ZIP文件的路径
    extract_to: 解压目标目录
    """
    # 检查ZIP文件是否存在
    if not os.path.exists(zip_path):
        print(f"文件不存在: {zip_path}")
        return

    # 如果目标目录不存在则创建它
    if not os.path.exists(extract_to):
        os.makedirs(extract_to)

    # 以只读方式打开ZIP文件并解压所有文件到目标目录
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
        print(f"成功解压到: {extract_to}")


def re_anno(idx_list):
    res_list = []
    file_path1 = "/your_path/uploads/jsonfile/instances_train_coco_rec.json"
    url = "http://localhost:5002/predict"
    llm_url = "http://localhost:8001/generate"
    unzip_file('/your_path/uploads/zipfile/sampled.zip','/your_path/uploads/zipfile/data')
    coco_api = COCO(file_path1)
    image_ids = coco_api.getImgIds()

    images = coco_api.imgs
    for idx in idx_list:
        cap = ""
        image = images[idx]
        bboxes = coco_api.imgToAnns[image['id']]
        file_name = image['file_name']
        # caption = image['caption']
        # for item in image['tokens_positive_eval']:
        #     cap1 = ""
        #     for index in item:
        #         cap1 = cap1 + caption[index[0]:index[1]] + " "
        #     cap1 = cap1[:-1]
        #     cap = cap + cap1 + ". "



        payload = {
            "prompt1": image['caption'],
            "model": "qwen-32b"
            }
        try:
            # 发送 POST 请求，使用 json 参数自动序列化 payload 并设置 Content-Type: application/json
            response = requests.post(llm_url, json=payload)

            # 检查 HTTP 响应状态码
            if response.status_code == 200:
                print("生成的结果:")
                print(json.dumps(response.json()['text'][0], ensure_ascii=False, indent=2))
                pattern = r'(\[.*?\])\s*$'
                text = response.json()['text'][0]
                match = re.search(pattern, text)
                if match:

                    list_str = match.group(1)
                    try:
                        my_list = ast.literal_eval(list_str)
                        for item in my_list:
                            cap = cap + item + ". "

                        print("转换为列表：", my_list)
                    except Exception as e:
                        print("转换出错：", e)
                    print("提取到的列表字符串：", list_str)
                else:
                    print("未匹配到列表。")
            else:

                print(f"请求失败，状态码: {response.status_code}")
                print("响应内容:", response.text)
        except requests.RequestException as e:
            print("请求失败，请检查服务是否启动或网络连接是否正常。")
            print("错误详情:", e)


        image_path = f"/your_path/uploads/zipfile/data/{file_name}"

        # 发送图片
        with open(image_path, "rb") as f:
            files = {'image': f}
            # 可选：自定义text_prompt
            data = {"caption":cap[:-2],"model":"grounding-x","image_name":file_name,"id":idx, "user":"10316361","passwd":"xxxxxxx","iou":0.6}
            response = requests.post(url, files=files, data=data)

        # 处理响应
        if response.status_code == 200:
            results = response.json()
            res_list.append(results)
            print("预测结果：", results)
        else:
            print("错误信息：", response.json())
    return res_list

if __name__ == '__main__':
    unzip_file('/your_path/uploads/zipfile/sampled.zip','/your_path/uploads/zipfile/data')
    coco_api = COCO(file_path1)
    image_ids = coco_api.getImgIds()
    re_anno(image_ids[0:10])