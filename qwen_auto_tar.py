import os
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import requests
from PIL import Image
import io
from dashscope import MultiModalConversation
import dashscope
# ============================================================================
# CONFIGURATION
# ============================================================================
# Qwen API 配置
QWEN_API_KEY = os.getenv("DASHSCOPE_API_KEY", "your-api-key-here")
QWEN_MODEL = "qwen-vl-plus"  # 可选: qwen-vl-plus, qwen-vl-max
# 数据集配置
TRAIN_DATA_DIR = "/root/img_sim/aic/train_400k"  # 训练数据目录（用于提取类别）
TEST_DATA_DIR = "/root/img_sim/aic/test_400k"    # 测试数据目录
OUTPUT_DIR = "./qwen_predictions"
BATCH_SIZE = 10
MAX_WORKERS = 4  # 并发请求数
RETRY_ATTEMPTS = 3
RETRY_DELAY = 0.5 # 秒
# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def extract_class_names_from_train(train_dir: str) -> List[str]:
    """
    从训练数据目录中提取类别名称
    Args:
        train_dir: 训练数据目录路径
    Returns:
        排序后的类别名称列表
    """
    train_path = Path(train_dir)
    if not train_path.exists():
        raise ValueError(f"训练数据目录不存在: {train_dir}")
    # 获取所有子目录（即类别目录）
    class_names = sorted([
        d.name for d in train_path.iterdir() 
        if d.is_dir()
    ])
    if not class_names:
        raise ValueError(f"在 {train_dir} 中未找到任何类别目录")
    
    print(f"[INFO] 从 {train_dir} 提取了 {len(class_names)} 个类别")
    return class_names

def get_image_base64(image_path: str) -> str:
    """将图像转换为 Base64 编码"""
    with open(image_path, 'rb') as f:
        image_data = f.read()
    return base64.b64encode(image_data).decode('utf-8')

def load_class_names(train_dir: str, class_names_file: str = None) -> List[str]:
    """
    加载类别名称列表
    
    优先级:
    1. 如果提供了 class_names_file 且存在，从文件加载
    2. 否则从训练目录提取，并保存到文件
    
    Args:
        train_dir: 训练数据目录
        class_names_file: 类别名称保存文件（可选）
    
    Returns:
        类别名称列表
    """
    # 尝试从文件加载
    if class_names_file and os.path.exists(class_names_file):
        print(f"[INFO] 从文件加载类别名称: {class_names_file}")
        with open(class_names_file, 'r', encoding='utf-8') as f:
            class_names = json.load(f)
        print(f"[INFO] 加载了 {len(class_names)} 个类别")
        return class_names
    
    # 从训练目录提取
    print(f"[INFO] 从训练目录提取类别名称...")
    class_names = extract_class_names_from_train(train_dir)
    
    # 保存到文件（如果指定了文件路径）
    if class_names_file:
        os.makedirs(os.path.dirname(class_names_file) or '.', exist_ok=True)
        with open(class_names_file, 'w', encoding='utf-8') as f:
            json.dump(class_names, f, ensure_ascii=False, indent=2)
        print(f"[INFO] 类别名称已保存到: {class_names_file}")
    
    return class_names

def get_test_images(test_dir: str) -> Dict[str, List[str]]:
    """
    获取测试数据中的所有图像路径
    
    Returns:
        {class_name: [image_paths]}
    """
    test_path = Path(test_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    
    image_dict = {}
    for class_dir in sorted(test_path.iterdir()):
        if class_dir.is_dir():
            class_name = class_dir.name
            images = [
                str(img) for img in class_dir.iterdir()
                if img.suffix.lower() in image_extensions
            ]
            if images:
                image_dict[class_name] = images
    
    return image_dict

def classify_image_with_qwen(
    image_path: str,
    class_names: List[str],
    model_name: str = QWEN_MODEL,
    api_key: str = QWEN_API_KEY,
    retry_attempts: int = RETRY_ATTEMPTS
) -> Dict:
    """
    使用 Qwen 多模态大模型分类单个图像
    
    Args:
        image_path: 图像文件路径
        class_names: 所有可能的类别名称
        model_name: 使用的模型
        api_key: API 密钥
        retry_attempts: 重试次数
    
    Returns:
        {
            'image_path': str,
            'top_1_pred': str,
            'top_5_pred': list,
            'confidence': float,
            'raw_response': dict,
            'success': bool,
            'error': str (if failed)
        }
    """
    
    # 构建类别列表字符串（为了避免过长的提示词，只显示前100个类别的摘要）
    if len(class_names) <= 100:
        class_list_str = ", ".join(class_names)
    else:
        class_list_str = f"{', '.join(class_names[:50])} ... (共 {len(class_names)} 个类别)"
    
    # 构建提示词
    prompt = f"""请分析这张图像，并从以下 {len(class_names)} 个类别中选择最合适的分类:

类别列表: {class_list_str}

请以 JSON 格式返回结果，包含:
1. "top_1": 最可能的类别
2. "top_5": 前5个最可能的类别（按概率排序）
3. "confidence": 对最可能类别的信心分数 (0-1)
4. "reasoning": 简短的分类理由

JSON格式示例:
{{
    "top_1": "class_name",
    "top_5": ["class1", "class2", "class3", "class4", "class5"],
    "confidence": 0.95,
    "reasoning": "原因说明"
}}

请只返回JSON，不要其他文字。"""
    # 重试逻辑
    for attempt in range(retry_attempts):
        try:
            # 读取图像并转为 Base64
            image_b64 = get_image_base64(image_path)
            image_url = f"data:image/jpeg;base64,{image_b64}"
            # 调用 Qwen API
            dashscope.api_key = api_key
            response = MultiModalConversation.call(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image_url},
                            {"type": "text", "text": prompt}
                        ]
                    }
                ],
                temperature=0.1  # 降低温度，使输出更确定
            )
            # 检查响应状态
            if response.status_code == 200:
                # 解析响应
                response_text = response.output.choices[0].message.content[0]['text']
                # 尝试提取 JSON
                try:
                    # 查找 JSON 部分
                    json_start = response_text.find('{')
                    json_end = response_text.rfind('}') + 1
                    
                    if json_start >= 0 and json_end > json_start:
                        json_str = response_text[json_start:json_end]
                        result_json = json.loads(json_str)
                    else:
                        raise ValueError("响应中未找到有效的 JSON")
                    
                    return {
                        'image_path': image_path,
                        'top_1_pred': result_json.get('top_1', 'unknown'),
                        'top_5_pred': result_json.get('top_5', []),
                        'confidence': float(result_json.get('confidence', 0.0)),
                        'reasoning': result_json.get('reasoning', ''),
                        'raw_response': response_text,
                        'success': True,
                        'error': None
                    }
                except (json.JSONDecodeError, ValueError) as e:
                    error_msg = f"JSON 解析失败: {str(e)}"
                    if attempt < retry_attempts - 1:
                        print(f"  [RETRY {attempt+1}] {image_path}: {error_msg}")
                        time.sleep(RETRY_DELAY)
                        continue
                    else:
                        return {
                            'image_path': image_path,
                            'top_1_pred': 'error',
                            'top_5_pred': [],
                            'confidence': 0.0,
                            'raw_response': response_text,
                            'success': False,
                            'error': error_msg
                        }
            else:
                error_msg = f"API 返回错误: {response.status_code}"
                if attempt < retry_attempts - 1:
                    print(f"  [RETRY {attempt+1}] {image_path}: {error_msg}")
                    time.sleep(RETRY_DELAY)
                    continue
                else:
                    return {
                        'image_path': image_path,
                        'top_1_pred': 'error',
                        'top_5_pred': [],
                        'confidence': 0.0,
                        'raw_response': str(response),
                        'success': False,
                        'error': error_msg
                    }
        
        except Exception as e:
            error_msg = str(e)
            if attempt < retry_attempts - 1:
                print(f"  [RETRY {attempt+1}] {image_path}: {error_msg}")
                time.sleep(RETRY_DELAY)
                continue
            else:
                return {
                    'image_path': image_path,
                    'top_1_pred': 'error',
                    'top_5_pred': [],
                    'confidence': 0.0,
                    'raw_response': '',
                    'success': False,
                    'error': error_msg
                }
    
    return {
        'image_path': image_path,
        'top_1_pred': 'error',
        'top_5_pred': [],
        'confidence': 0.0,
        'raw_response': '',
        'success': False,
        'error': '所有重试均失败'
    }

# ============================================================================
# MAIN CLASSIFICATION PIPELINE
# ============================================================================

def classify_all_images(
    test_dir: str,
    class_names: List[str],
    output_dir: str,
    max_workers: int = MAX_WORKERS,
    batch_size: int = BATCH_SIZE
) -> Dict:
    """
    对所有测试图像进行分类
    
    Returns:
        {
            'total_images': int,
            'successful': int,
            'failed': int,
            'predictions': [predictions],
            'per_class_accuracy': dict,
            'per_class_stats': dict
        }
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有测试图像
    print("[INFO] 正在加载测试数据...")
    image_dict = get_test_images(test_dir)
    
    # 创建图像列表和对应的真实标签
    all_images = []
    all_labels = []
    
    for class_name, images in image_dict.items():
        for img_path in images:
            all_images.append(img_path)
            all_labels.append(class_name)
    
    total_images = len(all_images)
    print(f"[INFO] 发现 {total_images} 张测试图像，分布在 {len(image_dict)} 个类别")
    
    # 批量分类
    all_predictions = []
    successful = 0
    failed = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交任务
        futures = {
            executor.submit(
                classify_image_with_qwen,
                image_path,
                class_names
            ): (image_path, true_label)
            for image_path, true_label in zip(all_images, all_labels)
        }
        
        # 处理完成的任务
        with tqdm(total=total_images, desc="分类进度") as pbar:
            for future in as_completed(futures):
                image_path, true_label = futures[future]
                
                try:
                    result = future.result()
                    result['true_label'] = true_label
                    all_predictions.append(result)
                    
                    if result['success']:
                        successful += 1
                    else:
                        failed += 1
                    
                    pbar.update(1)
                
                except Exception as e:
                    print(f"\n[ERROR] 处理 {image_path} 时出错: {e}")
                    failed += 1
                    pbar.update(1)
    
    # 计算统计信息
    print("\n[INFO] 计算统计信息...")
    
    # Top-1 准确率
    top1_correct = sum(
        1 for p in all_predictions 
        if p['success'] and p['top_1_pred'] == p['true_label']
    )
    top1_accuracy = top1_correct / successful if successful > 0 else 0.0
    
    # Top-5 准确率
    top5_correct = sum(
        1 for p in all_predictions 
        if p['success'] and p['true_label'] in p['top_5_pred']
    )
    top5_accuracy = top5_correct / successful if successful > 0 else 0.0
    
    # 按类别统计
    per_class_stats = {}
    for class_name in class_names:
        class_predictions = [p for p in all_predictions if p['true_label'] == class_name]
        if class_predictions:
            class_top1 = sum(
                1 for p in class_predictions 
                if p['success'] and p['top_1_pred'] == class_name
            )
            class_top5 = sum(
                1 for p in class_predictions 
                if p['success'] and class_name in p['top_5_pred']
            )
            
            per_class_stats[class_name] = {
                'total': len(class_predictions),
                'successful': sum(1 for p in class_predictions if p['success']),
                'top1_correct': class_top1,
                'top5_correct': class_top5,
                'top1_accuracy': class_top1 / len(class_predictions) if class_predictions else 0.0,
                'top5_accuracy': class_top5 / len(class_predictions) if class_predictions else 0.0,
                'avg_confidence': sum(p['confidence'] for p in class_predictions if p['success']) / sum(1 for p in class_predictions if p['success']) if any(p['success'] for p in class_predictions) else 0.0
            }
    
    # 保存结果
    results = {
        'total_images': total_images,
        'successful': successful,
        'failed': failed,
        'top1_accuracy': top1_accuracy,
        'top5_accuracy': top5_accuracy,
        'model_used': QWEN_MODEL,
        'num_classes': len(class_names),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'per_class_stats': per_class_stats
    }
    
    # 保存详细预测结果
    predictions_file = os.path.join(output_dir, "predictions_detailed.json")
    with open(predictions_file, 'w', encoding='utf-8') as f:
        # 为了避免文件过大，只保存关键信息
        simplified_predictions = [
            {
                'image_path': p['image_path'],
                'true_label': p['true_label'],
                'top_1_pred': p['top_1_pred'],
                'top_5_pred': p['top_5_pred'],
                'confidence': p['confidence'],
                'reasoning': p.get('reasoning', ''),
                'correct_top1': p['top_1_pred'] == p['true_label'] if p['success'] else False,
                'correct_top5': p['true_label'] in p['top_5_pred'] if p['success'] else False
            }
            for p in all_predictions
        ]
        json.dump(simplified_predictions, f, ensure_ascii=False, indent=2)
    
    # 保存汇总结果
    summary_file = os.path.join(output_dir, "summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    return results, all_predictions

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="使用 Qwen 多模态大模型对 5000 类测试数据进行分类")
    parser.add_argument("--train_dir", type=str, default=TRAIN_DATA_DIR, help="训练数据目录（用于提取类别）")
    parser.add_argument("--test_dir", type=str, default=TEST_DATA_DIR, help="测试数据目录")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR, help="输出目录")
    parser.add_argument("--model", type=str, default=QWEN_MODEL, help="使用的 Qwen 模型")
    parser.add_argument("--api_key", type=str, default=QWEN_API_KEY, help="DashScope API Key")
    parser.add_argument("--max_workers", type=int, default=MAX_WORKERS, help="并发工作线程数")
    parser.add_argument("--class_names_file", type=str, default=None, help="类别名称保存文件（可选）")
    
    args = parser.parse_args()
    
    # 设置 API Key
    if args.api_key == "your-api-key-here" or not args.api_key:
        raise ValueError("请设置 DASHSCOPE_API_KEY 环境变量或通过 --api_key 参数传入")
    
    print("="*70)
    print("Qwen 多模态大模型 - 5000 类图像分类")
    print("="*70)
    
    # 加载类别名称（从训练目录提取）
    print("\n[STEP 1] 加载类别名称...")
    class_names = load_class_names(
        train_dir=args.train_dir,
        class_names_file=args.class_names_file
    )
    print(f"✓ 加载了 {len(class_names)} 个类别")
    
    # 执行分类
    print("\n[STEP 2] 开始分类...")
    results, predictions = classify_all_images(
        test_dir=args.test_dir,
        class_names=class_names,
        output_dir=args.output_dir,
        max_workers=args.max_workers
    )
    
    # 打印结果汇总
    print("\n" + "="*70)
    print("分类结果汇总")
    print("="*70)
    print(f"总图像数:        {results['total_images']}")
    print(f"成功分类:        {results['successful']}")
    print(f"失败数:          {results['failed']}")
    print(f"类别数:          {results['num_classes']}")
    print(f"Top-1 准确率:    {results['top1_accuracy']*100:.2f}%")
    print(f"Top-5 准确率:    {results['top5_accuracy']*100:.2f}%")
    print(f"使用模型:        {results['model_used']}")
    print(f"处理时间:        {results['timestamp']}")
    
    # 显示类别排行
    print("\n[Top 10 最佳分类的类别 (Top-1)]")
    sorted_classes = sorted(
        results['per_class_stats'].items(),
        key=lambda x: x[1]['top1_accuracy'],
        reverse=True
    )[:10]
    for i, (class_name, stats) in enumerate(sorted_classes, 1):
        print(f"  {i}. {class_name}: {stats['top1_accuracy']*100:.2f}% ({stats['top1_correct']}/{stats['total']})")
    
    print("\n✓ 结果已保存到: " + args.output_dir)
    print(f"  - 详细预测: {os.path.join(args.output_dir, 'predictions_detailed.json')}")
    print(f"  - 汇总结果: {os.path.join(args.output_dir, 'summary.json')}")

if __name__ == "__main__":
    main()