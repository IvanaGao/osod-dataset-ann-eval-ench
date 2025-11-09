import base64
import requests
import re
import os
import json
from time import sleep
from datetime import datetime
from PIL import Image
from io import BytesIO
from collections import defaultdict


class DatasetQualityEvaluator:
    def __init__(self, similarity_threshold=0.5):
        self.similarity_threshold = similarity_threshold
        self.images_info = {}
        # 图片ID到图片信息的映射
        self.annotations_map = defaultdict(list)
        # 图片ID到标注列表的映射
        self.clip_url = "http://172.17.0.7:6006/predict"
        # CLIP服务地址

    def extract_entities(self, caption, tokens_positive_eval):
        """从caption中提取目标实体
        Args:
            caption (str): 原始描述文本
            tokens_positive_eval (list): 实体字符位置标记
        Returns:
            list: 提取的实体列表
        """
        entities = []
        for entity_group in tokens_positive_eval:
            entity_parts = []
            for char_range in entity_group:
                if len(char_range) != 2:
                    continue  # 跳过无效区间
                start, end = char_range
                entity_part = caption[start:end].strip()
                entity_parts.append(entity_part)
            # 合并多部分实体
            full_entity = " ".join(entity_parts).strip()
            if full_entity:
                entities.append(full_entity)
        return entities

    def load_annotations(self, annotations_path):
        """加载并预处理标注文件
        Args:
            annotations_path (str): 标注文件路径
        """
        try:
            with open(annotations_path, 'r') as f:
                data = json.load(f)

            # 处理图片信息
            self.images_info = {}
            for img in data['images']:
                # 提取实体
                entities = self.extract_entities(
                    img.get('caption', ''),
                    img.get('tokens_positive_eval', [])
                )
                img['entities'] = entities
                self.images_info[img['id']] = img

            # 处理标注信息
            self.annotations_map = defaultdict(list)
            for ann in data['annotations']:
                self.annotations_map[ann['image_id']].append(ann)

        except Exception as e:
            print(f"加载标注失败: {str(e)}")
            raise

    def find_image_info(self, image_path):
        """通过图片路径查找对应的图片信息
        Args:
            image_path (str): 图片文件路径
        Returns:
            dict: 图片信息字典或None
        """
        filename = os.path.basename(image_path)

        # 优先精确匹配文件名
        for img_id, img_info in self.images_info.items():
            if img_info['file_name'] == filename:
                return img_info

        # 次优匹配数字ID
        digits = re.findall(r'\d+', filename)
        if digits:
            last_digits = digits[-1]
            for img_id, img_info in self.images_info.items():
                if str(img_id) == last_digits or str(img_id) in filename:
                    return img_info
        return None

    def crop_and_encode(self, image_pil, bbox):
        """根据bbox裁剪图片并编码为base64
        Args:
            image_pil (PIL.Image): 原始图片对象
            bbox (list): [x, y, width, height]
        Returns:
            str: base64编码的图片或None
        """
        try:
            x, y, w, h = map(int, bbox)
            # 边界检查
            width, height = image_pil.size
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            w = max(1, min(w, width - x))
            h = max(1, min(h, height - y))

            cropped = image_pil.crop((x, y, x + w, y + h))
            buffered = BytesIO()
            cropped.save(buffered, format="JPEG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
        except Exception as e:
            print(f"裁剪失败: {str(e)}")
            return None

    def compute_similarity(self, encoded_image, target_entity):
        """调用CLIP服务计算相似度
        Args:
            encoded_image (str): base64编码的图片
            target_entity (str): 目标实体文本
        Returns:
            float: 相似度分数 (0.0~1.0)
        """
        try:
            payload = {
                "image": encoded_image,
                "text1": target_entity,
                "text2": target_entity  # 保持接口兼容
            }

            response = requests.post(
                self.clip_url,
                json=payload,
                timeout=30,
                headers={"Content-Type": "application/json"}
            )

            if response.status_code != 200:
                print(f"CLIP服务错误: {response.status_code}")
                return 0.0

            result = response.json()
            if result.get("state") == "success":
                return float(result["result"][0].get("probability", 0.0))
            return 0.0
        except Exception as e:
            print(f"相似度计算失败: {str(e)}")
            return 0.0

    def evaluate_image(self, image_path):
        """评估单张图片质量
        Args:
            image_path (str): 图片文件路径
        Returns:
            dict: 评估结果字典
        """
        # 查找图片元数据
        img_info = self.find_image_info(image_path)
        if not img_info:
            print(f"[警告] 未找到元数据: {os.path.basename(image_path)}")
            return None

        # 获取关联的标注和实体
        annotations = self.annotations_map.get(img_info['id'], [])
        entities = img_info.get('entities', [])

        # 加载原始图片
        try:
            with Image.open(image_path) as img:
                original = img.convert("RGB")
        except Exception as e:
            print(f"[错误] 图片加载失败: {str(e)}")
            return None

        results = []
        total_score = 0.0
        valid_count = 0

        # 处理每个标注区域
        for ann_idx, ann in enumerate(annotations):
            # 获取对应实体
            if ann_idx >= len(entities):
                print(f"[警告] 标注{ann_idx + 1}无对应实体")
                continue
            target_entity = entities[ann_idx]

            # 验证bbox格式
            bbox = ann.get('bbox', [])
            if len(bbox) != 4:
                print(f"[警告] 无效bbox格式: {bbox}")
                continue

            # 裁剪和编码
            encoded = self.crop_and_encode(original, bbox)
            if not encoded:
                continue

            # 计算相似度
            similarity = self.compute_similarity(encoded, target_entity)
            print(f"标注 {ann_idx + 1} [bbox:{bbox}] 目标:'{target_entity}' → 相似度: {similarity:.4f}")

            # 记录结果
            results.append({
                "bbox": bbox,
                "entity": target_entity,
                "similarity": similarity
            })
            total_score += similarity
            valid_count += 1

        # 计算最终评分
        final_score = total_score / valid_count if valid_count > 0 else 0.0
        status = "通过" if final_score >= self.similarity_threshold else "未通过"

        # 打印汇总信息
        print(f"\n图片评估汇总:")
        print(f"├─ 有效标注数: {valid_count}")
        print(f"├─ 总评分: {total_score:.4f}")
        print(f"├─ 平均评分: {final_score:.4f}")
        print(f"└─ 状态: {status}\n")

        return {
            "file_name": os.path.basename(image_path),
            "score": final_score,
            "details": results,
            "status": status
        }

    def evaluate_dataset(self, image_dir, annotations_path):
        """执行全量数据集评估
        Args:
            image_dir (str): 图片目录路径
            annotations_path (str): 标注文件路径
        Returns:
            list: 评估结果列表
        """
        self.load_annotations(annotations_path)

        reports = []
        valid_images = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if f.lower().endswith(('png', 'jpg', 'jpeg'))
        ]

        print(f"开始数据集评估，共发现 {len(valid_images)} 张图片")

        for idx, img_path in enumerate(valid_images, 1):
            print(f"\n{'=' * 40}")
            print(f"处理进度 ({idx}/{len(valid_images)})：{os.path.basename(img_path)}")
            report = self.evaluate_image(img_path)
            if report:
                reports.append(report)
                print(f"当前状态: {report['status']}，评分: {report['score']:.4f}")

        return reports

    def generate_report(self, reports):
        """生成评估报告并保存到文件
        Args:
            reports (list): 评估结果列表
        Returns:
            str: 生成的报告文件路径
        """
        if not reports:
            print("无有效评估结果")
            return None

        # 统计指标
        passed = sum(1 for r in reports if r['status'] == "通过")
        total = len(reports)
        scores = [r['score'] for r in reports]

        # 失败分析
        failed_details = []
        for r in reports:
            if r['status'] == "未通过":
                failed_crops = [
                    f"{d['entity']} (bbox:{d['bbox']}, 得分:{d['similarity']:.4f})"
                    for d in r['details']
                    if d['similarity'] < self.similarity_threshold
                ]
                failed_details.append({
                    "file": r['file_name'],
                    "score": r['score'],
                    "failed_crops": failed_crops
                })

        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = f"质量报告_{timestamp}.json"

        # 构建报告结构
        full_report = {
            "metadata": {
                "threshold": self.similarity_threshold,
                "generate_time": timestamp,
                "dataset_size": total
            },
            "statistics": {
                "pass_rate": f"{passed / total:.1%}",
                "average_score": f"{sum(scores) / total:.4f}",
                "max_score": f"{max(scores):.4f}",
                "min_score": f"{min(scores):.4f}",
                "passed_count": passed,
                "failed_count": total - passed
            },
            "details": reports,
            "failure_analysis": failed_details
        }

        # 保存报告
        with open(report_file, 'w') as f:
            json.dump(full_report, f, ensure_ascii=False, indent=2)

        print(f"完整报告已保存至: {report_file}")
        return report_file


if __name__ == "__main__":
    # 初始化评估器
    evaluator = DatasetQualityEvaluator(similarity_threshold=0.2)

    # 配置路径
    dataset_path = "/your_path/code/模型文件/datasets/grounding_pretrain_mini/images"
    annotations_path = "/your_path/code/模型文件/datasets/grounding_pretrain_mini/annotations/instances_mini_test.json"

    # 执行评估
    quality_reports = evaluator.evaluate_dataset(dataset_path, annotations_path)

    # 生成报告并读取聚合报告以打印关键指标
    if quality_reports:
        report_file = evaluator.generate_report(quality_reports)
        # 读取生成的报告
        with open(report_file, 'r') as f:
            full_report = json.load(f)

        # 打印关键指标
        print("\n关键指标:")
        print(f"评估图片总数: {full_report['metadata']['dataset_size']}")
        print(f"通过率: {full_report['statistics']['pass_rate']}")
        print(f"平均相似度: {full_report['statistics']['average_score']}")
    else:
        print("评估未产生有效结果")
