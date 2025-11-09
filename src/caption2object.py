import base64
import requests
from openai import OpenAI
# import openai
from tqdm import tqdm
import time
import json
from http import HTTPStatus
import json
import time
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import collections
import csv
import jsonlines
import re
import glob
from PIL import Image
import io
from lmdeploy.serve.openai.api_client import APIClient

# OpenAI API Key
api_key = "EMPTY"  # key


# Function to encode the image

def write_json(data, filepath):
    with open(filepath, "w") as f:
        json.dump(data, f)
    print("finished writing")


def encode_image_old(image_path):
    with open(image_path, "rb") as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode('utf-8')
    return encoded_image


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode('utf-8')
    try:
        image_data = open(image_path, 'rb').read()
        decoded_image = Image.open(io.BytesIO(image_data))
        decoded_image = decoded_image.convert('RGB')
        return encoded_image, decoded_image
    except Exception as e:
        print("Failed to decode image:", str(e), image_path)
        return encoded_image, None


# Client
client = OpenAI(api_key=api_key, base_url='http://10.55.33.23:30620/v1')  # 接口
model_name = client.models.list().data[0].id
print(model_name)


def predict(params):
    # prompt, query = params
    # prompt = prompt.format(query)
    image_path = params['file_path']
    # bbox = params['bbox']

    retry_count = 1
    retry_interval = 1
    for _ in range(retry_count):
        try:
            start_time = time.time()
            base64_image, decode_image = encode_image(image_path)
            if decode_image == None:
                continue

            # prompt = ('请你用1-2句话，概括性地，总结描述一下这张图。\n'
            #           '注意：\n'
            #           '1. 不要描述太多的细节信息。\n'
            #           '2. 请你只描述图片中有的内容，不要推测，不要猜测。\n'
            #           '3. 描述语言尽量简洁，直接描述图片内容。\n'
            #           '4. 不需要给出图片中的具体文字OCR内容。\n')

            # prompt = (f'The object in the bounding box with coordinates ({bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}) is correctly labeled in the image. Is this true? Answer Yes or No. Do not answer additional words. The coordinates are in the form of (xmin, ymin, w, h).')

            # prompt = (f'请判断这张图上坐标为 ({bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}) 的标注框是否为正确的开集目标检测标注框。回答 Yes 或 No。\n'
            #           '注意：\n'
            #           '1. 标注框坐标的格式为 (xmin, ymin, w, h)。\n'
            #           '2. 除了Yes或No，不要回答额外的单词。\n')

            # prompt = (f'In this picture， you need to determine whether or not the bounding box is an accurate and correct one in open-set object detection. '
            #           f'Answer me Yes or No, do not answer me additional words. The bounding box is [{bbox[0]}(xmin), {bbox[1]}(ymin), {bbox[2] + bbox[0]}(xmax), {bbox[3] + bbox[1]}(ymax).')

            prompt = (
                'Please list all the object categories within the image for later object detection without repetition, DO NOT HAVE ANY REPETITION!!, seperated by dots.'
                'Example: If the image contains "person", "bus", and "dog", your answer should be "person . bus . dog". Note, do not answer additional information. ')

            response = client.chat.completions.create(
                model=model_name,
                messages=[{
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': prompt},
                        {'type': 'image_url', 'image_url': {"url": f"data:image/jpeg;base64,{base64_image}"}}
                    ]
                }],
                temperature=0.8,
                top_p=0.95,
                max_tokens=512
            )
            # response = api_client.chat_completions_v1(model=model_name,
            #                                messages=messages)
            # for item in response:
            #     print(item)
            # print(response)
            content = response.choices[0].message.content
            # print(content)
            # print(time.time() - start_time)
            # print("no problem")
            return image_path, content

        except Exception as e:
            print("任务执行出错：", e)
            print('重新请求....')
            # retry_count += 1
            # retry_interval *= 2  # 指数退避策略，每次重试后加倍重试间隔时间
            print(image_path)
            print("---------------")
            continue
            # retry_interval += 1
            # time.sleep(retry_interval)

    return image_path, 'api请求失败'


def main(file_path, output_fname, img_dir):
    with open(file_path, "r") as f:
        data = json.load(f)

    input_data = []

    for sample in tqdm(data):
        file_name = sample['filename']

        file_name = img_dir + file_name.split("/")[-1]

        if os.path.exists(file_name):
            # bboxes = sample['bboxes']

            # for bbox in bboxes:
            input_data.append({
                "file_path": file_name,
                #    "bbox": bbox
            })
        # break

    start_time = time.time()

    return_lst = []

    with ThreadPoolExecutor(max_workers=32) as executor:  # Qwen最大一秒20个
        ## 同步调用.submit之后直接.result（一个进程执行完才能下一个进程）
        # output_data = [executor.submit(predict, prompt.format(query)).result() for query in input_data]
        # 异步调用（多进程并发执行）
        futures = [executor.submit(predict, query) for query in input_data]
        print('32')
        query2res = collections.defaultdict(int)  # 因为异步等待结果，返回的顺序是不定的，所以记录一下进程和输入数据的对应
        # 异步等待结果（返回顺序和原数据顺序可能不一致） ，直接predict函数里返回结果？

        for job in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            image_path, content = job.result(timeout=None)
            if content == 'api请求失败':
                print(content)
                continue
            if content[-1] == '.':
                content = content[0:-1]
            print("quwei:", content)
            content_list = content.split('.')
            print(content_list)
            content_list = list(set(content_list))
            print(content_list)
            content_unique = ''
            for item in content_list:
                content_unique = content_unique + item.strip() + '.'
            content = content_unique[0:-1]
            print(content)
            return_lst.append({
                "file_path": image_path,
                # "bbox": bbox,
                "res": content
            })

    end_time = time.time()  #
    total_run_time = round(end_time - start_time, 3)
    print('Total_run_time: {} s'.format(total_run_time))

    write_json(return_lst, output_fname)


if __name__ == '__main__':

    fnames_lst = ["wukong_0347", "wukong_0348", "wukong_0349", "wukong_0350", "wukong_0351", "wukong_0352",
                  "wukong_0353"]

    for fname in fnames_lst:
        json_file = f"/workspace/mount/b100/shij/wukong_cncap_check/image_name/{fname}.json"
        output_file = f"/your_path/anno/{fname}.json"
        img_dir = f"/workspace/mount/b100/shij/wukong_cncap_check/wukong_0122/{fname}/"

        main(json_file, output_file, img_dir)

    # "train-0006-of-0724-4176b717-9327-4233-a4b9-0893e7ee0411", "train-0008-of-0724-66c67765-0e40-4cca-967d-aac753461a28", "train-0009-of-0724-c536bb93-0dcb-41d7-b3bf-ad2fbc76379d"
    # "train-0010-of-0724-7ce3a1d3-599c-4eb0-8061-353e23e19b05", "train-0011-of-0724-e0788179-e263-4920-a1ff-3fb2558c4beb", "train-0012-of-0724-5a97ffeb-4ddc-444f-b0cf-c0af1f19eabb"
    # "train-0013-of-0724-5a5da7fb-e81c-45c9-ad3d-080f519055f3", "train-0014-of-0724-a9da0840-fd55-4968-a1df-883995188fbc", "train-0015-of-0724-a6a89da9-cec1-4295-9195-fdf2d682d215"
    # "train-0016-of-0724-60747090-233c-4768-9fdd-ee2a12d55451"