import base64
import requests
import re
import os
import json
from time import sleep
from PIL import Image


class DatasetQualityEvaluator:
    def __init__(self, similarity_threshold=0.5, batch_size=32):
        self.similarity_threshold = similarity_threshold
        self.batch_size = batch_size
        self._printed_examples = False

        # 服务地址配置
        self.internvl2_url = "http://172.17.0.6:8000/process_image"
        self.clip_url = "http://172.17.0.7:6006/predict"

    def extract_last_digits(self, filename):
        """提取文件名中最后一个连续数字序列"""
        matches = re.findall(r'\d+', filename)
        return matches[-1] if matches else ''

    def safe_b64encode(self, image_path):
        """标准化的base64编码方法"""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def generate_caption(self, image_path):
        """生成图片描述"""
        try:
            encoded_image = self.safe_b64encode(image_path)
            data = {
                "image": encoded_image,
                "prompt": "Describe the image in one sentence in English."
            }
            response = requests.post(
                self.internvl2_url,
                json=data,
                timeout=30,
                headers={"Content-Type": "application/json"}
            )
            if response.status_code != 200:
                print(f"InternVL2 service error: {response.status_code} - {response.text[:200]}")
                return ""
            result = response.json()
            if result.get("state") != "success":
                print(f"Caption generation failed: {result.get('message', 'Unknown error')}")
                return ""
            raw_text = result.get("result", "")
            if isinstance(raw_text, list):
                raw_text = " ".join(raw_text)
            return raw_text.strip()
        except Exception as e:
            print(f"Error generating caption: {str(e)}")
            return ""

    def compute_caption_similarity(self, image_path, model_caption, json_caption):
        """计算文本相似度"""
        try:
            encoded_image = self.safe_b64encode(image_path)
            payload = {
                "image": encoded_image,
                "text1": model_caption,
                "text2": json_caption
            }
            response = requests.post(
                self.clip_url,
                json=payload,
                timeout=30,
                headers={"Content-Type": "application/json"}
            )
            if response.status_code != 200:
                print(f"CLIP service error: {response.status_code} - {response.text[:200]}")
                return 0.0
            result = response.json()
            if result.get("state") == "success" and isinstance(result.get("result"), list) and len(
                    result["result"]) > 0:
                first_result = result["result"][0]
                if isinstance(first_result, dict) and "probability" in first_result:
                    return float(first_result["probability"])
                elif isinstance(first_result, dict) and "category" in first_result:
                    print(f"CLIP result missing probability field: {first_result}")
                    return 0.5
            return 0.0
        except Exception as e:
            print(f"Error computing caption similarity: {str(e)}")
            return 0.0

    def find_annotation(self, image_path, json_annotations):
        """优化的标注匹配算法"""
        image_filename = os.path.basename(image_path)
        image_id_part = self.extract_last_digits(image_filename)
        checked_annos = []

        # 第一轮匹配：优先文件名匹配
        for anno in json_annotations['images']:
            anno_filename = os.path.basename(anno['file_name'])
            anno_id_part = self.extract_last_digits(anno_filename)

            # 1. 精确匹配
            if anno_filename == image_filename:
                return anno
            # 2. 不区分大小写匹配
            if anno_filename.lower() == image_filename.lower():
                return anno
            # 3. 数字部分匹配
            if image_id_part and anno_id_part and image_id_part == anno_id_part:
                return anno
            checked_annos.append(anno)

        # 第二轮匹配：尺寸验证+模糊匹配
        try:
            with Image.open(image_path) as img:
                actual_width, actual_height = img.size
        except Exception as e:
            print(f"Error loading image {image_path}: {str(e)}")
            return None

        # 准备基础名称比较
        base_name = re.sub(r'\d+', '', os.path.splitext(image_filename)[0]).lower().strip('_')

        for anno in checked_annos:
            # 尺寸验证
            if anno.get('height') != actual_height or anno.get('width') != actual_width:
                continue

            # 文件名模糊匹配
            anno_filename = os.path.basename(anno['file_name'])
            anno_base = re.sub(r'\d+', '', os.path.splitext(anno_filename)[0]).lower().strip('_')

            # 基础名称匹配
            if base_name == anno_base:
                return anno
            if base_name in anno_base or anno_base in base_name:
                return anno

        return None

    def evaluate_image_quality(self, image_path, json_annotations):
        """单图质量评估"""
        matching_annotation = self.find_annotation(image_path, json_annotations)
        if not matching_annotation:
            print(f"No matching annotation found for: {os.path.basename(image_path)}")
            return self.direct_evaluate_image(image_path)

        json_caption = matching_annotation.get("caption", "").strip()
        model_caption = self.generate_caption(image_path)
        if not model_caption:
            print(f"Warning: {os.path.basename(image_path)} failed to generate a valid caption")
            return 0.0

        max_retries = 2
        caption_similarity = 0.0
        for attempt in range(max_retries):
            caption_similarity = self.compute_caption_similarity(image_path, model_caption, json_caption)
            if caption_similarity > 0 or attempt == max_retries - 1:
                break
            print(f"Retrying caption similarity computation (attempt {attempt + 1}/{max_retries})")
            sleep(1)

        print(f"Evaluation result for: {os.path.basename(image_path)}")
        print(f"├─ Model Caption: {model_caption}")
        print(f"├─ JSON Caption: {json_caption}")
        print(f"└─ Caption Similarity (CLIP): {caption_similarity:.4f} (threshold: {self.similarity_threshold})\n")
        return caption_similarity

    def direct_evaluate_image(self, image_path):
        """直接评估方法"""
        caption = self.generate_caption(image_path)
        if not caption:
            return 0.0
        words = re.findall(r'\b\w+\b', caption.lower())
        meaningful_words = [w for w in words if len(w) > 2 and w not in {'the', 'and', 'this', 'that', 'with'}]
        base_score = min(0.6, len(meaningful_words) * 0.1)
        print(f"Direct evaluation for: {os.path.basename(image_path)}")
        print(f"├─ Generated Caption: {caption}")
        print(f"└─ Base Score: {base_score:.4f} (threshold: {self.similarity_threshold})\n")
        return base_score

    def evaluate_dataset(self, image_dir, annotations_path):
        """数据集评估"""
        try:
            with open(annotations_path, 'r') as f:
                annotations = json.load(f)
        except Exception as e:
            print(f"Failed to load annotation file: {str(e)}")
            return []

        valid_images = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if f.lower().endswith(('jpg', 'jpeg', 'png'))
        ]
        print(f"Starting dataset evaluation, total images: {len(valid_images)}")
        results = []
        for idx, img_path in enumerate(valid_images, 1):
            print(f"Processing ({idx}/{len(valid_images)}): {os.path.basename(img_path)}")
            score = self.evaluate_image_quality(img_path, annotations)
            results.append((img_path, score))
        return results


if __name__ == "__main__":
    evaluator = DatasetQualityEvaluator(similarity_threshold=0.4)
    dataset_path = "/your_path/code/模型文件/datasets/grounding_pretrain_mini/images"
    annotations_path = "/your_path/code/模型文件/datasets/grounding_pretrain_mini/annotations/instances_mini_test.json"
    quality_report = evaluator.evaluate_dataset(dataset_path, annotations_path)

    if quality_report:
        passed = sum(1 for _, s in quality_report if s >= evaluator.similarity_threshold)
        print(f"\nEvaluation completed, pass rate: {passed / len(quality_report):.1%} ({passed}/{len(quality_report)})")
        print(f"Average caption similarity: {sum(s for _, s in quality_report) / len(quality_report):.4f}")
        failed_images = [(path, score) for path, score in quality_report if score < evaluator.similarity_threshold]
        if failed_images:
            print(f"\nImages that did not pass evaluation (total {len(failed_images)}):")
            for path, score in sorted(failed_images, key=lambda x: x[1]):
                print(f"  {os.path.basename(path)}: {score:.4f}")
    else:
        print("Evaluation failed, no valid report generated")