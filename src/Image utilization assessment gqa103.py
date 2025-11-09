import os
import re
import base64
import json
import numpy as np
import requests
from time import sleep
from io import BytesIO
from PIL import Image
import random  # 添加random模块用于随机抽样
# 导入SentenceTransformer及其工具，用于计算文本语义相似度
from sentence_transformers import SentenceTransformer, util

# 加载句子编码模型，使用本地模型文件路径
embedding_model = SentenceTransformer('/your_path/code/模型文件/all-MiniLM-L6-v2')
print("sentence-transformers/all-MiniLM-L6-v2加载模型成功")


# 全局停用词集合
STOP_WORDS = {
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'in', 'on', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to',
    'from', 'up', 'down', 'of', 'off', 'over', 'under', 'again', 'further',
    'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
    'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
    'do', 'you', 'i'
}


def pil_image_to_base64(image: Image.Image, format="JPEG"):
    """将PIL图像转换为base64字符串"""
    buffered = BytesIO()
    image.save(buffered, format=format)
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


def file_to_base64(image_path):
    """将文件转换为base64字符串"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')


class CaptionModel:
    def __init__(self, model_name, service_url="http://172.17.0.7:8000/process_image"):
        """
        初始化CaptionModel，加载InternVL2-8B服务。
        :param model_name: 模型名称（仅作标识）
        :param service_url: InternVL2服务接口地址
        """
        self.model_name = model_name
        self.service_url = service_url

    def generate_caption(self, image_input) -> str:
        """
        调用InternVL2服务生成图片描述：
          - 支持PIL.Image对象或图片路径；
          - 将图片转换为base64字符串；
          - 调用服务接口；
          - 处理响应并清洗文本（去除描述前缀）。
        """
        try:
            # 支持PIL Image对象或文件路径
            if isinstance(image_input, str):
                encoded_image = file_to_base64(image_input)
            else:
                encoded_image = pil_image_to_base64(image_input)

            data = {
                "image": encoded_image,
                "prompt": "List the main objects in the image, separated by commas"  # 要求英文输出
            }
            response = requests.post(self.service_url, json=data, timeout=30,
                                     headers={"Content-Type": "application/json"})
            if response.status_code != 200:
                print(f"InternVL2服务异常：{response.status_code} - {response.text[:200]}")
                return ""
            result = response.json()
            if result.get("state") != "success":
                print(f"生成描述失败：{result.get('message', '未知错误')}")
                return ""
            raw_text = result.get("result", "")
            if isinstance(raw_text, list):
                raw_text = " ".join(raw_text)
            clean_text = raw_text.replace("\n", " ").strip()
            # 去除前缀说明文字
            clean_text = re.sub(r'^(The image contains|In the image|This image shows|I can see).*?[:,]', '', clean_text)
            print("InternVL2调用成功")
            return clean_text
        except Exception as e:
            print(f"生成描述严重错误：{str(e)}")
            return ""


class CLIPModel:
    def __init__(self, model_name, service_url="http://172.17.0.8:6005/predict"):
        """
        初始化CLIPModel，加载CLIP服务。
        :param model_name: 模型名称（仅作标识）
        :param service_url: CLIP服务接口地址
        """
        self.model_name = model_name
        self.service_url = service_url
        self._similarity_cache = {}  # 添加缓存以提高效率

    def get_similarity(self, image_input, text: str) -> float:
        """
        调用CLIP服务计算图文相似度：
          - 支持PIL.Image对象或图片路径；
          - 将图像转换为base64格式（并加上data URI前缀）；
          - 构造请求payload；
          - 解析服务返回的相似度结果。
        """
        if not text:
            return 0.0

        # 生成缓存键（针对PIL图像使用id，文件路径直接使用）
        cache_key = (str(id(image_input)) if not isinstance(image_input, str) else image_input, text)
        if cache_key in self._similarity_cache:
            return self._similarity_cache[cache_key]

        try:
            # 支持PIL Image对象或文件路径
            if isinstance(image_input, str):
                encoded_image = file_to_base64(image_input)
            else:
                encoded_image = pil_image_to_base64(image_input)

            image_data = f"data:image/jpeg;base64,{encoded_image}"
            payload = {
                "text": text,
                "image": image_data
            }
            response = requests.post(self.service_url, json=payload, timeout=30,
                                     headers={"Content-Type": "application/json"})
            if response.status_code != 200:
                print(f"CLIP服务异常：{response.status_code} - {response.text[:200]}")
                return 0.0
            result = response.json()
            if result.get("state") == "success" and isinstance(result.get("result"), list) and len(result["result"]) > 0:
                first_result = result["result"][0]
                if isinstance(first_result, dict) and "probability" in first_result:
                    similarity = float(first_result["probability"])
                    self._similarity_cache[cache_key] = similarity
                    return similarity
                elif isinstance(first_result, dict) and "category" in first_result:
                    print(f"CLIP结果没有probability字段: {first_result}")
                    return 0.5
            print(f"无法从响应中提取相似度: {result}")
            return 0.0
        except Exception as e:
            print(f"计算相似度严重错误：{str(e)}")
            return 0.0


def extract_english_objects(caption: str):
    """
    从英文描述中提取可能的物体（过滤停用词、重复项）
    """
    if not caption:
        return []

    candidates = []
    # 如果存在逗号，则认为是以逗号分隔的列表
    if ',' in caption:
        items = [item.strip().lower() for item in caption.split(',')]
    else:
        # 否则使用正则提取所有单词
        items = re.findall(r'\b[a-zA-Z]+\b', caption.lower())

    for item in items:
        if item in STOP_WORDS:
            continue
        if len(item) < 2:
            continue
        if item not in candidates:
            candidates.append(item)
    return candidates


def normalize_text(text):
    """标准化文本，用于比较时忽略一些小的差异"""
    text = text.lower().strip()
    if text.endswith('s') and not text.endswith('ss'):
        text = text[:-1]
    if text.startswith('a '):
        text = text[2:]
    if text.startswith('an '):
        text = text[3:]
    if text.startswith('the '):
        text = text[4:]
    return text


def find_annotation_in_json(image_path, json_data):
    """查找与图片匹配的标注（更全面的匹配策略）"""
    image_filename = os.path.basename(image_path)
    print(f"  查找标注: {image_filename}")

    for img in json_data.get('images', []):
        file_name = img.get('file_name', '')
        if os.path.basename(file_name) == image_filename:
            print(f"  找到精确匹配: {file_name}")
            return img

    image_id_part = ''.join(c for c in image_filename if c.isdigit())
    for img in json_data.get('images', []):
        file_name = img.get('file_name', '')
        file_basename = os.path.basename(file_name)
        anno_id_part = ''.join(c for c in file_basename if c.isdigit())
        if image_id_part and anno_id_part and image_id_part == anno_id_part:
            print(f"  找到ID匹配: {file_name} (ID: {image_id_part})")
            return img

    image_stem = os.path.splitext(image_filename)[0]
    for img in json_data.get('images', []):
        file_name = img.get('file_name', '')
        file_stem = os.path.splitext(os.path.basename(file_name))[0]
        if image_stem == file_stem:
            print(f"  找到名称匹配: {file_name}")
            return img

    if image_id_part.isdigit():
        image_id_int = int(image_id_part)
        for img in json_data.get('images', []):
            if img.get('id') == image_id_int:
                print(f"  找到ID数值匹配: {img.get('file_name')} (ID: {image_id_int})")
                return img

    print(f"  未找到匹配")
    return None


def extract_entities_from_caption_and_tokens(caption, tokens_positive_eval):
    """
    根据caption和tokens_positive_eval提取目标实体，并进行清洗过滤
    tokens_positive_eval格式为: [[[start_idx, end_idx]], [[start_idx, end_idx], [start_idx, end_idx]]]
    优化：将同一组的token合并为一个完整的实体，而不是截取其中最长的token。
    """
    if not caption or not tokens_positive_eval:
        return []

    entities = []
    for token_group in tokens_positive_eval:
        tokens = []
        for span in token_group:
            if len(span) == 2:
                start_idx, end_idx = span
                token_text = caption[start_idx:end_idx].strip()
                # 去除左右标点
                token_text = re.sub(r'^[^\w]+|[^\w]+$', '', token_text)
                if not token_text:
                    continue
                # 过滤停用词和过短的词
                if token_text.lower() in STOP_WORDS or len(token_text) < 2:
                    continue
                tokens.append(token_text)
        if tokens:
            # 将同一组的token合并为一个完整实体（用空格拼接）
            entity = " ".join(tokens)
            if entity not in entities:
                entities.append(entity)
    return entities


def calculate_json_entity_coverage(json_entities, model_candidates, similarity_threshold=0.5):
    """
    计算模型候选目标中的覆盖率：
    - JSON实体先进行去重（基于normalize_text去重）。
    - 对于每个模型候选目标，判断是否存在至少一个JSON实体与之语义匹配（余弦相似度>=similarity_threshold）。
    - 覆盖率 = (匹配到的模型候选目标数) / (模型候选目标总数)
    返回值为：(匹配到的候选目标数, 模型候选目标总数, 未匹配的候选目标列表, 覆盖率)
    """
    if not model_candidates:
        return 0, 0, [], 0.0

    # 对 JSON 实体去重（基于normalize_text后的结果）
    unique_json_entities = []
    seen = set()
    for entity in json_entities:
        norm_entity = normalize_text(entity)
        if norm_entity not in seen:
            seen.add(norm_entity)
            unique_json_entities.append(entity)

    normalized_json_entities = [normalize_text(entity) for entity in unique_json_entities]
    normalized_model_candidates = [normalize_text(cand) for cand in model_candidates]

    # 使用预训练模型编码文本
    json_embeddings = embedding_model.encode(normalized_json_entities, convert_to_tensor=True)
    model_embeddings = embedding_model.encode(normalized_model_candidates, convert_to_tensor=True)

    covered_candidates = []  # 收集匹配上的模型候选目标
    candidate_match_detail = {}  # 可选：记录每个候选目标匹配上的JSON实体

    # 对每个模型候选目标，检查是否能匹配上任意一个JSON实体
    for i, candidate in enumerate(normalized_model_candidates):
        candidate_embedding = model_embeddings[i]
        # 计算该候选目标与所有去重后的JSON实体的余弦相似度
        cos_scores = util.cos_sim(candidate_embedding, json_embeddings)  # shape: (1, len(unique_json_entities))
        cos_scores_list = cos_scores.squeeze().tolist()
        # 如果只有一个候选目标，toList()可能直接返回float，将其包装为列表
        if isinstance(cos_scores_list, float):
            cos_scores_list = [cos_scores_list]
        matched = False
        matching_entities = []
        for j, score in enumerate(cos_scores_list):
            if score >= similarity_threshold:
                matched = True
                matching_entities.append(unique_json_entities[j])
        if matched:
            covered_candidates.append(model_candidates[i])
            candidate_match_detail[model_candidates[i]] = matching_entities

    covered_count = len(covered_candidates)
    total_candidates = len(model_candidates)
    coverage = covered_count / total_candidates if total_candidates > 0 else 0.0
    # 未匹配的模型候选目标（这里返回的是未覆盖的候选目标列表）
    unmatched_candidates = [cand for cand in model_candidates if cand not in covered_candidates]

    return covered_count, total_candidates, unmatched_candidates, coverage


def evaluate_image_utilization(image_path, clip_model, caption_model, json_data=None):
    """
    对单张图片进行评估：
      - 使用InternVL2生成图片描述（英文）；
      - 提取描述中的候选目标；
      - 如果提供了JSON标注，从tokens_positive_eval和caption提取实体；
      - 使用上面的函数计算覆盖率，覆盖率 = (匹配的模型候选目标数) / (模型候选目标数)【结果必定不大于1】。
    """
    try:
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
        else:
            image = image_path
    except Exception as e:
        print(f"加载图片失败: {e}")
        return None

    model_caption = caption_model.generate_caption(image)
    if not model_caption:
        print("未能生成有效描述.")
        return {"model_caption": "", "candidates": [], "json_caption": "", "json_entities": [],
                "json_entity_coverage": 0.0, "unmatched_json_entities": []}

    model_candidates = extract_english_objects(model_caption)
    print("CLIP调用成功")

    json_caption = ""
    json_entities = []
    json_entity_coverage = 0.0
    unmatched_json_entities = []

    if json_data and isinstance(image_path, str):
        image_data = find_annotation_in_json(image_path, json_data)
        if image_data and 'caption' in image_data and 'tokens_positive_eval' in image_data:
            json_caption = image_data['caption']
            json_entities = extract_entities_from_caption_and_tokens(
                json_caption, image_data['tokens_positive_eval']
            )

            if json_entities and model_candidates:
                # 注意这里返回的是匹配的模型候选目标数、模型候选目标总数、未匹配的候选目标列表、覆盖率
                matched_count, total_candidates, unmatched, coverage = calculate_json_entity_coverage(
                    json_entities, model_candidates
                )
                json_entity_coverage = coverage
                # 为保持输出一致，将未匹配候选目标赋值给unmatched_json_entities
                unmatched_json_entities = unmatched

    result = {
        "model_caption": model_caption,
        "candidates": model_candidates,
        "json_caption": json_caption,
        "json_entities": json_entities,
        "json_entity_coverage": json_entity_coverage,
        "unmatched_json_entities": unmatched_json_entities
    }
    return result


def evaluate_dataset_utilization(image_dir, annotations_path=None, limit=None):
    """
    遍历指定文件夹及其子文件夹下的图片，对每张图片调用评估函数，
    并统计平均JSON实体覆盖率。
    修改：
    - 使用os.walk递归查找所有子目录中的图片
    - 计算JSON实体在模型候选目标中的覆盖率
    - 直接使用英文描述和目标
    - 支持限制处理图片数量（用于调试）
    - 随机抽样1000张图片进行测试
    """
    caption_model = CaptionModel(model_name="InternVL2-8B")
    clip_model = CLIPModel(model_name="clip-vit-large-patch14")

    json_data = None
    if annotations_path and os.path.exists(annotations_path):
        try:
            with open(annotations_path, 'r') as f:
                json_data = json.load(f)
            print(f"成功加载标注文件: {annotations_path}")
            image_count = len(json_data.get('images', []))
            annotation_count = len(json_data.get('annotations', []))
            print(f"JSON数据统计: {image_count} 图像, {annotation_count} 标注")
        except Exception as e:
            print(f"加载标注文件失败: {str(e)}")

    # 递归获取所有图片路径
    all_image_paths = []
    for root, dirs, files in os.walk(image_dir):
        for fname in files:
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                all_image_paths.append(os.path.join(root, fname))

    print(f"共找到 {len(all_image_paths)} 张图片（包括所有子目录）")

    # 随机抽样1000张图片
    sample_size = min(1000, len(all_image_paths))  # 最多抽样1000张图片
    image_paths = random.sample(all_image_paths, sample_size)
    print(f"从中随机抽样{sample_size}张进行测试")

    # 如果limit为正整数，则只处理前limit张图片；否则处理抽样结果
    if limit and isinstance(limit, int) and limit > 0:
        image_paths = image_paths[:limit]
        print(f"进一步限制为前 {limit} 张图片（用于调试）")

    total_images = len(image_paths)
    results = {}
    json_entity_coverages = []
    json_with_entities_count = 0

    print(f"开始处理 {total_images} 张图片...")
    for idx, img_path in enumerate(image_paths, 1):
        print(f"\n[{idx}/{total_images}] 正在处理图片: {img_path}")
        res = evaluate_image_utilization(img_path, clip_model, caption_model, json_data)
        if res is not None:
            results[img_path] = res

            if res["json_entities"]:
                json_with_entities_count += 1
                json_entity_coverages.append(res["json_entity_coverage"])

            print(f"  模型描述: {res['model_caption']}")
            print(f"  模型候选目标: {res['candidates']}")

            if res["json_entities"]:
                print(f"  JSON描述: {res['json_caption']}")
                print(f"  JSON实体: {res['json_entities']}")
                print(f"  未匹配的JSON实体: {res['unmatched_json_entities']}")
                print(f"  JSON实体覆盖率: {res['json_entity_coverage']:.3f}")
        else:
            print(f"  处理失败: {img_path}")

    avg_json_entity_coverage = np.mean(json_entity_coverages) if json_entity_coverages else 0.0

    dataset_report = {
        "num_images": total_images,
        "json_entities_count": json_with_entities_count,
        "avg_json_entity_coverage": avg_json_entity_coverage,
        "details": results
    }
    return dataset_report


if __name__ == '__main__':
    # 设置图片数据集和标注文件路径
    # dataset_dir = "/your_path/code/模型文件/datasets/grounding_pretrain_mini/images"
    # annotations_path = "/your_path/code/模型文件/datasets/grounding_pretrain_mini/annotations/instances_mini_test.json"
    # dataset_dir = "/your_path/refc/train2014/train2014"
    # annotations_path = "/your_path/refc/refcoco/annotations/instances_train_coco_rec.json"
    dataset_dir = "/your_path/code/模型文件/datasets/train_random_1000"
    annotations_path = "/your_path/code/模型文件/datasets/365/objects365_train.json"
    # 执行评估，不限制处理图片数量（如需调试可传入limit参数，如limit=10）
    report = evaluate_dataset_utilization(dataset_dir, annotations_path, limit=None)

    print("\n数据集利用率评估报告：")
    print(f"图片总数: {report['num_images']}")
    print(f"有JSON实体标注的图片数: {report['json_entities_count']}")
    print(f"JSON实体在模型输出中的平均覆盖率: {report['avg_json_entity_coverage']:.3f}")

    print("\n评估详细结果（前5条）:")
    count = 0
    for img_path, res in report["details"].items():
        if count >= 5:
            break
        print(f"\n图片: {img_path}")
        print(f"  模型描述: {res['model_caption']}")
        print(f"  模型候选目标: {res['candidates']}")
        if res["json_entities"]:
            print(f"  JSON描述: {res['json_caption']}")
            print(f"  JSON实体: {res['json_entities']}")
            print(f"  未匹配的JSON实体: {res['unmatched_json_entities']}")
            print(f"  JSON实体覆盖率: {res['json_entity_coverage']:.3f}")
        count += 1

    print(f"\n... 共 {len(report['details'])} 条结果")