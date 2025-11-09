import os
from PIL import Image
import numpy as np
from tqdm import tqdm


class ImageResolutionEvaluator:
    def __init__(self):
        # 设定基准分辨率
        self.base_width = 576
        self.base_height = 576
        self.base_area = self.base_width * self.base_height

        # 设定最低分辨率阈值
        self.min_width = 224
        self.min_height = 224
        self.min_area = self.min_width * self.min_height

        # 中间等级分辨率
        self.mid_width = 576
        self.mid_height = 576
        self.mid_area = self.mid_width * self.mid_height

    def calculate_single_image_score(self, image_path):
        """计算单张图片的分辨率得分，并返回图片宽度和高度"""
        try:
            # 读取图片
            img = Image.open(image_path)
            width, height = img.size
            area = width * height

            # 低于最低阈值判定为0分
            if area < self.min_area:
                return 0.0, width, height

            # 计算分阶段得分
            elif area < self.mid_area:
                # 计算在min到mid之间的比例，得分0-50分
                ratio = (area - self.min_area) / (self.mid_area - self.min_area)
                score = ratio * 50
            else:
                # 面积达到或超过基准得100分
                ratio = (area - self.mid_area) / (self.base_area - self.mid_area)
                score = 50 + ratio * 50

            return round(score, 2), width, height

        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            return 0.0, None, None

    def evaluate_dataset(self, dataset_path):
        """评估整个数据集"""
        # 获取所有图片文件
        image_files = []
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}

        for root, _, files in os.walk(dataset_path):
            for file in files:
                if os.path.splitext(file)[1].lower() in valid_extensions:
                    image_files.append(os.path.join(root, file))

        # 存储评估结果
        results = {
            'scores': [],
            'statistics': {}
        }

        # 初始化统计变量
        valid_widths = []
        valid_heights = []
        high_res_count = 0  # 得分>=50
        mid_res_count = 0  # 得分>0且<50
        low_res_count = 0  # 得分为0

        # 评估每张图片
        print("Evaluating dataset resolution scores...")
        for image_path in tqdm(image_files):
            score, width, height = self.calculate_single_image_score(image_path)
            results['scores'].append({
                'image_path': image_path,
                'resolution_score': score,
                'width': width,
                'height': height
            })

            if width is not None and height is not None:
                valid_widths.append(width)
                valid_heights.append(height)

            # 更新统计分类
            if score >= 50:
                high_res_count += 1
            elif score > 0:
                mid_res_count += 1
            else:
                low_res_count += 1

        # 计算统计信息
        scores = [item['resolution_score'] for item in results['scores']]
        total_images = len(scores)
        statistics = {
            'mean_score': round(np.mean(scores), 2) if scores else 0,
            'median_score': round(np.median(scores), 2) if scores else 0,
            'min_score': round(min(scores), 2) if scores else 0,
            'max_score': round(max(scores), 2) if scores else 0,
            'std_score': round(np.std(scores), 2) if scores else 0,
            'total_images': total_images,
            'high_resolution_count': high_res_count,
            'high_resolution_percentage': round((high_res_count / total_images) * 100, 2) if total_images else 0,
            'medium_resolution_count': mid_res_count,
            'medium_resolution_percentage': round((mid_res_count / total_images) * 100, 2) if total_images else 0,
            'low_resolution_count': low_res_count,
            'low_resolution_percentage': round((low_res_count / total_images) * 100, 2) if total_images else 0,
            'average_width': round(np.mean(valid_widths), 2) if valid_widths else 0,
            'average_height': round(np.mean(valid_heights), 2) if valid_heights else 0,
        }

        results['statistics'] = statistics
        return results

    def generate_report(self, results):
        """生成评估报告"""
        report = "图片数据集分辨率质量评估报告\n"
        report += "================================\n\n"

        # 总体统计信息
        stats = results['statistics']
        report += "总体统计信息:\n"
        report += f"总图片数量: {stats['total_images']}\n"
        report += f"平均得分: {stats['mean_score']}\n"
        report += f"中位数得分: {stats['median_score']}\n"
        report += f"最低得分: {stats['min_score']}\n"
        report += f"最高得分: {stats['max_score']}\n"
        report += f"标准差: {stats['std_score']}\n\n"

        # 分辨率分类统计
        report += "分辨率分类统计:\n"
        report += f"高分辨率(>=576×576)图片: {stats['high_resolution_count']}张，占比 {stats['high_resolution_percentage']}%\n"
        report += f"中等分辨率(224×224至576×576)图片: {stats['medium_resolution_count']}张，占比 {stats['medium_resolution_percentage']}%\n"
        report += f"低分辨率(<224×224)图片: {stats['low_resolution_count']}张，占比 {stats['low_resolution_percentage']}%\n\n"

        # 平均尺寸统计
        report += f"平均图片宽度: {stats['average_width']} 像素\n"
        report += f"平均图片高度: {stats['average_height']} 像素\n\n"

        return report


def main():
    evaluator = ImageResolutionEvaluator()
    dataset_path = "/your_path/code/模型文件/datasets/grounding_pretrain_mini/images"
    results = evaluator.evaluate_dataset(dataset_path)
    report = evaluator.generate_report(results)
    print(report)
    with open('resolution_evaluation_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)


if __name__ == "__main__":
    main()
