#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Object365-v1 ➜ COCO (region caption) · 批量优化版
· 批量区域处理 + 极速图像加载 + 智能请求管理
· 不改任何业务逻辑/输出格式，仅优化网络请求效率
"""

import os
import sys
import json
import time
import signal
import base64
import threading
import itertools
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm
from pycocotools.coco import COCO
import cv2

# ─────────── 用户可调 ─────────── #
ROOT = '/your_path/code/pythonProject14/object365_v1'
image_dir = f'{ROOT}/train'
annotations_file = f'{ROOT}/annotations/objects365_train.json'

# InternVL2 服务
internvl2_host = '172.17.0.1'
ports = [8000]

# 并发 & 编码
img_threads = 8  # 图像级并发数
jpeg_quality = 60  # 平衡质量和速度
region_max_side = 256

# 批量处理配置
batch_size = 16  # 每批次处理的区域数量，根据GPU内存调整

# 缓存 & 性能
image_cache_size = 512  # 图像缓存容量
request_timeout = 180  # 批量请求需要更长超时时间
max_retries = 3  # 最大重试次数

# 输出 & 断点
chunk_size = 1024
save_every_imgs = 500  # 减少保存频率
log_every_imgs = 100  # 减少日志频率
start_idx_default = 581632  # 1024 × 570
chunk_default = 568 # 当前已完成的 chunk 序号
# ─────────────────────────────── #

# ========== 0. 极速图像加载器 ==========
try:
    from turbojpeg import TurboJPEG

    jpeg_reader = TurboJPEG()
    print("[加载器] 使用 TurboJPEG 加速")
except ImportError:
    jpeg_reader = None
    print("[加载器] 使用 OpenCV (未安装 TurboJPEG)")


class ImageLoader:
    """带缓存的智能图像加载器"""

    def __init__(self, cache_size=512):
        self.cache = {}
        self.lock = threading.Lock()
        self.cache_size = cache_size
        self.access_counter = {}
        self.counter = 0

    def load(self, path):
        with self.lock:
            # 检查缓存
            if path in self.cache:
                self.access_counter[path] = self.counter
                self.counter += 1
                return self.cache[path]

            # 加载图像
            if jpeg_reader:
                try:
                    with open(path, 'rb') as f:
                        img = jpeg_reader.decode(f.read())
                except:
                    img = cv2.imread(path)
            else:
                img = cv2.imread(path)

            if img is None:
                return None

            # 更新缓存
            if len(self.cache) >= self.cache_size:
                # LRU 淘汰
                oldest = min(self.access_counter, key=self.access_counter.get)
                del self.cache[oldest]
                del self.access_counter[oldest]

            self.cache[path] = img
            self.access_counter[path] = self.counter
            self.counter += 1
            return img


# 全局图像加载器
image_loader = ImageLoader(cache_size=image_cache_size)


# ========== 1. 智能请求会话管理 ==========
class RequestManager:
    """智能请求管理器：连接池 + 负载均衡 + 指数退避"""

    def __init__(self, host, ports, pool_size):
        self.host = host
        self.ports = ports
        self.port_cycle = itertools.cycle(ports)
        self.sessions = []
        self.lock = threading.Lock()
        self.init_pool(pool_size)

    def init_pool(self, pool_size):
        adapter = HTTPAdapter(
            pool_connections=pool_size * 2,
            pool_maxsize=pool_size * 2,
            max_retries=Retry(
                total=3,
                backoff_factor=0.3,
                status_forcelist=[500, 502, 503, 504]
            )
        )

        for _ in range(pool_size):
            session = requests.Session()
            session.mount('http://', adapter)
            self.sessions.append(session)

    def get_session(self):
        tid = threading.get_ident()
        return self.sessions[tid % len(self.sessions)]

    def get_url(self, endpoint='process_image'):
        with self.lock:
            return f'http://{self.host}:{next(self.port_cycle)}/{endpoint}'

    def post_batch(self, regions_data, timeout=request_timeout, max_retries=max_retries):
        """批量处理请求"""
        session = self.get_session()
        url = self.get_url('process_batch')

        payload = {"regions": regions_data}

        for attempt in range(max_retries):
            try:
                response = session.post(
                    url,
                    json=payload,
                    timeout=timeout + attempt * 10  # 批量请求需要更长超时
                )
                response.raise_for_status()
                return response.json()
            except Exception as e:
                if attempt < max_retries - 1:
                    sleep_time = 0.2 * (2 ** attempt)  # 指数退避
                    time.sleep(sleep_time)
                    print(f"批量请求重试 {attempt + 1}/{max_retries}: {str(e)}")
                else:
                    raise RuntimeError(f"批量请求失败: {str(e)}")
        raise RuntimeError("所有重试均失败")

    def post(self, payload, timeout=request_timeout, max_retries=max_retries):
        """兼容原有的单个请求"""
        session = self.get_session()
        url = self.get_url('process_image')

        for attempt in range(max_retries):
            try:
                response = session.post(
                    url,
                    json=payload,
                    timeout=timeout + attempt * 5
                )
                response.raise_for_status()
                return response.json()
            except Exception as e:
                if attempt < max_retries - 1:
                    sleep_time = 0.2 * (2 ** attempt)
                    time.sleep(sleep_time)
                else:
                    raise RuntimeError(f"请求失败: {str(e)}")
        raise RuntimeError("所有重试均失败")


# 全局请求管理器
request_manager = RequestManager(
    host=internvl2_host,
    ports=ports,
    pool_size=img_threads * 2
)


# ========== 2. 零拷贝 ROI 处理 ==========
def crop_resize_encode(arr, bbox):
    """零拷贝裁剪 + 智能缩放 + 高效编码"""
    H, W = arr.shape[:2]
    x, y, w, h = map(int, bbox)

    # 边界安全裁剪
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    if x2 <= x1 or y2 <= y1:
        return ""

    # 零拷贝视图
    roi = arr[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    # 智能缩放
    scale = region_max_side / max(rh, rw)
    if scale < 1.0:
        new_w, new_h = int(rw * scale), int(rh * scale)
        roi = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 高效编码
    _, buf = cv2.imencode('.jpg', roi, [
        cv2.IMWRITE_JPEG_QUALITY, jpeg_quality,
        cv2.IMWRITE_JPEG_OPTIMIZE, 1,
        cv2.IMWRITE_JPEG_PROGRESSIVE, 1
    ])
    return base64.b64encode(buf).decode('ascii')


# ========== 3. 批量描述生成 ==========
def gen_desc_batch(regions_data):
    """批量生成描述"""
    try:
        result = request_manager.post_batch(regions_data)
        if result.get('state') != 'success':
            raise RuntimeError('批量API状态错误')

        results = result.get('results', [])
        descriptions = {}

        for res in results:
            region_id = res.get('region_id')
            if res.get('state') == 'success':
                txt = res.get('result', '').strip()
                if txt and txt.lower() != 'unknown':
                    descriptions[region_id] = txt
                else:
                    descriptions[region_id] = None
            else:
                descriptions[region_id] = None

        return descriptions
    except Exception as e:
        print(f"批量描述生成失败: {str(e)}")
        raise


def gen_desc_single(b64, cat):
    """单个描述生成（备用）"""
    prompt = (
        f"Focus only on the {cat} in this region. "
        f"Briefly describe its visual appearance and features in English, "
        f"using no more than 8 words. "
        f"Do not mention actions, background, or unrelated objects. "
        f"Exclude any non-visual attributes."
    )

    payload = {
        "image": b64,
        "prompt": prompt,
        "max_new_tokens": 32
    }

    try:
        result = request_manager.post(payload)
        if result.get('state') != 'success':
            raise RuntimeError('API状态错误')

        txt = result['result'][0].strip() if isinstance(result['result'], list) else str(result['result']).strip()

        if not txt or txt.lower() == cat.lower():
            raise RuntimeError('无效输出')

        return txt
    except Exception as e:
        print(f"单个描述生成失败: {str(e)}")
        raise


# ========== 4. COCO 基础信息 ==========
print("加载COCO注解...")
coco = COCO(annotation_file=annotations_file)
img_ids = sorted(coco.getImgIds())
catid2name = {c['id']: c['name'] for c in coco.dataset['categories']}

# 预加载图像路径
print("预加载图像路径...")
img_paths = {}
for img_id in tqdm(img_ids, desc="图像路径"):
    file_name = coco.imgs[img_id]['file_name']
    img_paths[img_id] = os.path.join(image_dir, file_name)

base_coco = {
    "info": {"year": "2023", "version": "1.0",
             "description": "Object365→COCO", "contributor": "script",
             "url": "", "date_created": "2023-01-01"},
    "licenses": [{"id": 1, "name": "", "url": ""}],
    "categories": [
        {"id": c["id"], "name": c["name"],
         "supercategory": c.get("supercategory", c["name"])}
        for c in coco.dataset['categories']]
}

# ========== 5. 断点恢复优化 ==========
ckpt_path = os.path.join(os.path.dirname(annotations_file), 'checkpoint.json')
start_idx = start_idx_default
chunk_idx = chunk_default
bad_imgs = invalid_imgs = 0
current_coco = {
    "info": base_coco["info"], "licenses": base_coco["licenses"],
    "categories": base_coco["categories"], "images": [], "annotations": []
}

if os.path.exists(ckpt_path):
    with open(ckpt_path) as f:
        ck = json.load(f)
    if ck.get('current_chunk', 0) >= chunk_default:
        start_idx = ck['start_idx']
        chunk_idx = ck['current_chunk']
        bad_imgs = ck.get('bad_images', 0)
        invalid_imgs = ck.get('invalid_images', 0)
        tmp_p = os.path.join(os.path.dirname(annotations_file),
                             f'objects365_train_det_rec_{chunk_idx}_tmp.json')
        if os.path.exists(tmp_p):
            with open(tmp_p) as f:
                current_coco = json.load(f)
            start_idx = chunk_idx * chunk_size + len(current_coco['images'])
print(f'从 idx={start_idx} 开始，chunk={chunk_idx}')


# ========== 6. 保存断点优化 ==========
def save_ck(i):
    tmp_p = os.path.join(os.path.dirname(annotations_file),
                         f'objects365_train_det_rec_{chunk_idx}_tmp.json')
    with open(tmp_p, 'w', encoding='utf-8') as f:
        json.dump(current_coco, f, indent=2, ensure_ascii=False)
    with open(ckpt_path, 'w') as f:
        json.dump({
            "start_idx": i,
            "current_chunk": chunk_idx,
            "bad_images": bad_imgs,
            "invalid_images": invalid_imgs,
            "timestamp": time.time()
        }, f, indent=2)
    print(f'\n[保存] idx={i}, chunk={chunk_idx}')


# ========== 7. 信号处理 ==========
def _sig(s, f):
    save_ck(globals().get('global_i', start_idx))
    sys.exit(0)


signal.signal(signal.SIGINT, _sig)
signal.signal(signal.SIGTERM, _sig)

# ========== 8. 输出目录 ==========
out_dir = os.path.join(os.path.dirname(annotations_file),
                       'object365v1目标指代性方位关系检测')
os.makedirs(out_dir, exist_ok=True)


# ========== 9. 批量优化的单图处理 ==========
def process_one(idx):
    """批量优化后的单图处理流程"""
    img_id = img_ids[idx]
    info = coco.imgs[img_id]
    path = img_paths[img_id]

    # 加载图像
    arr = image_loader.load(path)
    if arr is None:
        return idx, None, None, 'bad'

    # 获取注解
    anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id))
    if not anns:
        return idx, None, None, 'skip'

    # 准备所有区域数据
    regions_data = []
    for i, ann in enumerate(anns):
        cat_name = catid2name[ann['category_id']]
        b64 = crop_resize_encode(arr, ann['bbox'])
        if b64:
            prompt = (
                f"Focus only on the {cat_name} in this region. "
                f"Briefly describe its visual appearance and features in English, "
                f"using no more than 8 words. "
                f"Do not mention actions, background, or unrelated objects. "
                f"Exclude any non-visual attributes."
            )
            regions_data.append({
                "image": b64,
                "prompt": prompt,
                "region_id": i
            })

    if not regions_data:
        return idx, None, None, 'invalid'

    try:
        # 分批处理区域
        all_descriptions = {}
        for i in range(0, len(regions_data), batch_size):
            batch = regions_data[i:i + batch_size]
            batch_results = gen_desc_batch(batch)
            all_descriptions.update(batch_results)

        # 构建caption和spans
        valid_descs = []
        valid_indices = []
        for i in range(len(anns)):
            if i in all_descriptions and all_descriptions[i]:
                valid_descs.append(all_descriptions[i])
                valid_indices.append(i)

        if not valid_descs:
            return idx, None, None, 'invalid'

        # 直接拼接所有描述
        caption = valid_descs[0]
        spans = [[0, len(valid_descs[0])]]
        pos = len(valid_descs[0])

        for desc in valid_descs[1:]:
            caption += desc
            start = pos
            end = start + len(desc)
            spans.append([start, end])
            pos = end

        # 构造COCO条目
        img_entry = {
            "id": info['id'],
            "width": info['width'],
            "height": info['height'],
            "file_name": info['file_name'],
            "license": 1,
            "caption": caption,
            "tokens_positive_eval": [[s] for s in spans]
        }

        # 仅保存有效注解
        ann_entries = []
        for idx_idx, i in enumerate(valid_indices):
            ann = anns[i]
            ann_entries.append({
                "id": ann['id'],
                "image_id": img_id,
                "category_id": ann['category_id'],
                "bbox": ann['bbox'],
                "area": ann.get('area', ann['bbox'][2] * ann['bbox'][3]),
                "segmentation": ann.get('segmentation', [[]]),
                "iscrowd": ann.get('iscrowd', 0),
                "tokens_positive": [spans[idx_idx]]
            })

        return idx, img_entry, ann_entries, 'ok'

    except Exception as e:
        print(f"批量处理失败，尝试单个处理: {str(e)}")
        # 如果批量失败，回退到单个处理
        return process_one_fallback(idx, arr, anns, info)


def process_one_fallback(idx, arr, anns, info):
    """回退到单个处理的逻辑"""
    try:
        results = [None] * len(anns)
        for i, ann in enumerate(anns):
            cat_name = catid2name[ann['category_id']]
            b64 = crop_resize_encode(arr, ann['bbox'])
            if b64:
                try:
                    desc = gen_desc_single(b64, cat_name)
                    results[i] = desc
                except:
                    results[i] = None
            else:
                results[i] = None

        # 其余逻辑与原来相同
        valid_descs = []
        valid_indices = []
        for i, desc in enumerate(results):
            if desc:
                valid_descs.append(desc)
                valid_indices.append(i)

        if not valid_descs:
            return idx, None, None, 'invalid'

        caption = valid_descs[0]
        spans = [[0, len(valid_descs[0])]]
        pos = len(valid_descs[0])

        for desc in valid_descs[1:]:
            caption += desc
            start = pos
            end = start + len(desc)
            spans.append([start, end])
            pos = end

        img_entry = {
            "id": info['id'],
            "width": info['width'],
            "height": info['height'],
            "file_name": info['file_name'],
            "license": 1,
            "caption": caption,
            "tokens_positive_eval": [[s] for s in spans]
        }

        ann_entries = []
        for idx_idx, i in enumerate(valid_indices):
            ann = anns[i]
            ann_entries.append({
                "id": ann['id'],
                "image_id": img_entry["id"],
                "category_id": ann['category_id'],
                "bbox": ann['bbox'],
                "area": ann.get('area', ann['bbox'][2] * ann['bbox'][3]),
                "segmentation": ann.get('segmentation', [[]]),
                "iscrowd": ann.get('iscrowd', 0),
                "tokens_positive": [spans[idx_idx]]
            })

        return idx, img_entry, ann_entries, 'ok'
    except:
        return idx, None, None, 'invalid'


# ========== 10. 优化执行流程 ==========
def process_batch(start, end):
    """批量处理图像"""
    results = {}
    with ThreadPoolExecutor(max_workers=img_threads) as executor:
        futures = {executor.submit(process_one, i): i for i in range(start, end)}

        for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"处理 {start}-{end}",
                dynamic_ncols=True
        ):
            idx = futures[future]
            results[idx] = future.result()

    return results


# 主处理循环
t0 = time.time()
total_processed = 0
progress = tqdm(total=len(img_ids) - start_idx, desc="总体进度")

print(f"✅ 使用批量处理优化，batch_size={batch_size}")

while start_idx < len(img_ids):
    # 确定当前批次大小
    batch_end = min(start_idx + save_every_imgs, len(img_ids))

    # 处理当前批次
    batch_results = process_batch(start_idx, batch_end)

    # 按顺序处理结果
    for idx in sorted(batch_results.keys()):
        _, img_ent, ann_ents, flag = batch_results[idx]
        global_i = idx

        if flag == 'bad':
            bad_imgs += 1
        elif flag == 'invalid' or flag == 'skip':
            invalid_imgs += 1
        else:
            current_coco['images'].append(img_ent)
            current_coco['annotations'].extend(ann_ents)
            total_processed += 1

            # 进度更新
            if total_processed % log_every_imgs == 0:
                avg_time = (time.time() - t0) / total_processed
                progress.set_postfix(avg=f"{avg_time:.2f}s/img")

        # 保存检查点
        if (global_i - chunk_default * chunk_size) % save_every_imgs == 0:
            save_ck(global_i + 1)

        # 达到chunk_size写盘
        if len(current_coco['images']) >= chunk_size:
            out_p = os.path.join(out_dir, f'objects365_train_det_rec_{chunk_idx}.json')
            with open(out_p, 'w', encoding='utf-8') as f:
                json.dump(current_coco, f, indent=2, ensure_ascii=False)

            tmp_p = os.path.join(os.path.dirname(annotations_file),
                                 f'objects365_train_det_rec_{chunk_idx}_tmp.json')
            if os.path.exists(tmp_p):
                os.remove(tmp_p)

            chunk_idx += 1
            current_coco = {
                "info": base_coco["info"],
                "licenses": base_coco["licenses"],
                "categories": base_coco["categories"],
                "images": [],
                "annotations": []
            }
            save_ck(global_i + 1)

        progress.update(1)
        start_idx = global_i + 1

progress.close()

# ========== 11. 最终处理 ==========
if current_coco['images']:
    out_p = os.path.join(out_dir, f'objects365_train_det_rec_{chunk_idx}.json')
    with open(out_p, 'w', encoding='utf-8') as f:
        json.dump(current_coco, f, indent=2, ensure_ascii=False)
    tmp_p = os.path.join(os.path.dirname(annotations_file),
                         f'objects365_train_det_rec_{chunk_idx}_tmp.json')
    if os.path.exists(tmp_p):
        os.remove(tmp_p)

if os.path.exists(ckpt_path):
    os.remove(ckpt_path)

elapsed = time.time() - t0
if total_processed:
    print(f"\n[统计] 处理 {total_processed} 张 | 平均 {elapsed / total_processed:.2f}s | 总 {elapsed:.1f}s")
print(f"缺失 {bad_imgs}  无效/跳过 {invalid_imgs}  输出目录 {out_dir}")
print(f"✅ 批量优化完成，batch_size={batch_size}")