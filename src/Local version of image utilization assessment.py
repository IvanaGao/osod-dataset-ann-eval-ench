import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"  # 只使用2号和3号GPU
import re
import base64
import json
import numpy as np
import torch
from time import sleep
from io import BytesIO
from PIL import Image
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModel, AutoProcessor
import open_clip

# --------------------- 初始化配置 ---------------------
embedding_model = SentenceTransformer('/your_path/code/pythonProject14/Tool Code/all-MiniLM-L6-v2')
print("sentence-transformers/all-MiniLM-L6-v2加载模型成功")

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

# --------------------- 工具函数 ---------------------
def pil_image_to_base64(image: Image.Image, format="JPEG"):
    buffered = BytesIO()
    image.save(buffered, format=format)
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def file_to_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

# --------------------- 模型类 ---------------------
class CaptionModel:
    def __init__(self, model_name, model_path="/your_path/code/pythonProject14/InternVL2-8B"):
        self.model_name = model_name
        print(f"正在加载InternVL2模型从: {model_path}")
        try:
            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
            if torch.cuda.is_available():
                self.model = self.model.to(torch.device("cuda:0"))
            print(f"InternVL2模型加载成功，当前设备: {self.model.device}")
        except Exception as e:
            raise RuntimeError(f"InternVL2模型加载失败: {str(e)}")

    def generate_caption(self, image_input) -> str:
        try:
            if isinstance(image_input, str):
                image = Image.open(image_input).convert('RGB')
            else:
                image = image_input

            prompt = "List the main objects in the image, separated by commas"
            inputs = self.processor(
                text=prompt,
                images=image,
                return_tensors="pt",
                padding=True,
                truncation=True
            )

            if torch.cuda.is_available():
                inputs = inputs.to("cuda:0")

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    pixel_values=inputs.pixel_values,
                    max_new_tokens=100,
                    num_beams=5,
                    early_stopping=True
                )

            raw_text = self.processor.decode(outputs[0], skip_special_tokens=True)
            clean_text = raw_text.replace("\n", " ").strip()
            clean_text = re.sub(r'^(The image contains|In the image|This image shows|I can see).*?[:,]', '', clean_text)
            print("InternVL2调用成功")
            return clean_text
        except Exception as e:
            print(f"生成描述错误：{str(e)}")
            return ""

class CLIPModel:
    def __init__(self, model_name, model_path="/your_path/code/pythonProject14/clip-vit-large-patch14"):
        self.model_name = model_name
        self._similarity_cache = {}
        print(f"正在加载CLIP模型从: {model_path}")
        try:
            from transformers import CLIPProcessor, CLIPModel
            self.model = CLIPModel.from_pretrained(model_path).to(torch.device("cuda:1"))
            self.processor = CLIPProcessor.from_pretrained(model_path)
            print(f"CLIP模型加载成功，当前设备: {self.model.device}")
        except Exception as e:
            raise RuntimeError(f"加载本地CLIP模型失败: {str(e)}")

    def get_similarity(self, image_input, text: str) -> float:
        if not text:
            return 0.0

        cache_key = (str(id(image_input)) if not isinstance(image_input, str) else image_input, text)
        if cache_key in self._similarity_cache:
            return self._similarity_cache[cache_key]

        try:
            if isinstance(image_input, str):
                image = Image.open(image_input).convert('RGB')
            else:
                image = image_input

            inputs = self.processor(text=[text], images=image, return_tensors="pt", padding=True)
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda:1") for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                similarity = outputs.logits_per_image.item()

            self._similarity_cache[cache_key] = similarity
            return similarity
        except Exception as e:
            print(f"计算相似度错误：{str(e)}")
            return 0.0

# --------------------- 数据处理函数 ---------------------
def extract_english_objects(caption: str):
    if not caption:
        return []
    candidates = []
    if ',' in caption:
        items = [item.strip().lower() for item in caption.split(',')]
    else:
        items = re.findall(r'\b[a-zA-Z]+\b', caption.lower())
    for item in items:
        if item in STOP_WORDS or len(item) < 2:
            continue
        if item not in candidates:
            candidates.append(item)
    return candidates

def normalize_text(text):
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
    image_filename = os.path.basename(image_path)
    print(f"  查找标注: {image_filename}")
    for img in json_data.get('images', []):
        file_name = img.get('file_name', '')
        if os.path.basename(file_name) == image_filename:
            print(f"  找到精确匹配: {file_name}")
            return img
    # ...（其余匹配逻辑保持不变）...

# 修改点1：函数参数名变更
def extract_entities_from_caption_and_tokens(caption, tokens_negative):  # 参数名修改
    if not caption or not tokens_negative:  # 变量名修改
        return []
    entities = []
    for token_group in tokens_negative:  # 变量名修改
        tokens = []
        for span in token_group:
            if len(span) == 2:
                start_idx, end_idx = span
                token_text = caption[start_idx:end_idx].strip()
                token_text = re.sub(r'^[^\w]+|[^\w]+$', '', token_text)
                if not token_text:
                    continue
                if token_text.lower() in STOP_WORDS or len(token_text) < 2:
                    continue
                tokens.append(token_text)
        if tokens:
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
    try:
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
        else:
            image = image_path
    except Exception as e:
        print(f"加载图片失败: {e}")
        return None

    model_caption = caption_model.generate_caption(image)
    model_candidates = extract_english_objects(model_caption)
    print(f"模型候选目标: {model_candidates}")

    json_caption = ""
    json_entities = []
    json_entity_coverage = 0.0
    unmatched_json_entities = []

    if json_data and isinstance(image_path, str):
        image_data = find_annotation_in_json(image_path, json_data)
        # 修改点2：字段名变更
        if image_data and 'caption' in image_data and 'tokens_negative' in image_data:  # 字段名修改
            json_caption = image_data['caption']
            json_entities = extract_entities_from_caption_and_tokens(
                json_caption, image_data['tokens_negative']  # 字段名修改
            )
            print(f"JSON实体: {json_entities}")

            if json_entities and model_candidates:
                matched_count, total_candidates, unmatched, coverage = calculate_json_entity_coverage(
                    json_entities, model_candidates
                )
                json_entity_coverage = coverage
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
    遍历指定文件夹下的图片，对每张图片调用评估函数，
    并统计平均JSON实体覆盖率，同时输出处理进度和调用成功信息。
    修改：
    - 计算JSON实体在模型候选目标中的覆盖率；
    - 直接使用英文描述和目标；
    - 支持限制处理图片数量（用于调试），默认为处理所有图片。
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

    image_paths = [os.path.join(image_dir, fname) for fname in os.listdir(image_dir)
                   if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    # 如果limit为正整数，则只处理前limit张图片；否则处理全部图片
    if limit and isinstance(limit, int) and limit > 0:
        image_paths = image_paths[:limit]
        print(f"将处理限制为前 {limit} 张图片（用于调试）")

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
    # dataset_dir = "/your_path/code/pythonProject14/data/refcoco数据集/train2014/train2014"
    # annotations_path = "/your_path/code/pythonProject14/data/refcoco数据集/refcoco/finetune_refcoco_train.json"

    dataset_dir = "/your_path/code/pythonProject14/data/测试数据集/images"
    annotations_path = "/your_path/code/pythonProject14/data/测试数据集/annotations/instances_mini_test.json"

    # 执行评估，不限制处理图片数量（如需调试可传入limit参数，如limit=10）
    report = evaluate_dataset_utilization(dataset_dir, annotations_path, limit=5)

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