import os
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageStat
import multiprocessing as mp
from tqdm import tqdm
import logging
from dataclasses import dataclass
from typing import List, Tuple

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class CleaningConfig:
    """清洗配置参数"""
    min_brightness: float = 30.0      # 最小亮度阈值
    max_brightness: float = 220.0     # 最大亮度阈值
    min_file_size: int = 1024         # 最小文件大小(字节)
    required_channels: int = 3        # 要求的通道数
    min_dimension: int = 32           # 最小图像尺寸
    entropy_threshold: float = 1.0    # 最小信息熵阈值

class ImageCleaner:
    def __init__(self, config: CleaningConfig = None):
        self.config = config or CleaningConfig()
        self.valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        
    def calculate_brightness(self, image_array: np.ndarray) -> float:
        """计算图像亮度"""
        if len(image_array.shape) == 3:
            # 转换为灰度图计算亮度
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array
        return np.mean(gray)
    
    def calculate_entropy(self, image_array: np.ndarray) -> float:
        """计算图像信息熵"""
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array
        
        # 计算直方图
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.ravel() / hist.sum()
        
        # 计算熵
        entropy = -np.sum(hist * np.log2(hist + 1e-7))
        return entropy
    
    def has_invalid_exif(self, image_path: str) -> bool:
        """检查图像是否有无效的EXIF数据"""
        try:
            with Image.open(image_path) as img:
                # 尝试获取EXIF数据
                exif_data = img.getexif()
                # 如果没有EXIF数据，直接返回
                if not exif_data:
                    return False
                
                # 尝试访问EXIF数据来触发可能的错误
                # 这里我们尝试读取一些基本的EXIF标签
                try:
                    # 尝试读取方向标签，这是触发错误的地方
                    if hasattr(img, '_getexif'):
                        exif = img._getexif()
                        if exif:
                            # 尝试获取方向信息
                            orientation = exif.get(0x0112)
                    return False
                except (SyntaxError, ValueError, TypeError, KeyError) as e:
                    if "not a TIFF file" in str(e) or "IIU" in str(e):
                        return True
                    return False
                    
        except (SyntaxError, ValueError, TypeError, KeyError) as e:
            if "not a TIFF file" in str(e) or "IIU" in str(e):
                return True
            return False
        except Exception:
            return False
    
    def is_corrupted_image(self, image_path: str) -> bool:
        """检查图像是否损坏"""
        try:
            # 方法1: 使用PIL快速检查
            with Image.open(image_path) as img:
                img.verify()
            
            # 方法2: 检查无效的EXIF数据
            if self.has_invalid_exif(image_path):
                return True
            
            # 方法3: 使用OpenCV进一步验证
            img_array = cv2.imread(image_path)
            if img_array is None:
                return True
                
            return False
        except (SyntaxError, ValueError, TypeError, KeyError) as e:
            # 捕获TIFF头格式错误
            if "not a TIFF file" in str(e) or "IIU" in str(e):
                return True
            return True
        except Exception:
            return True
    
    def check_image_quality(self, image_path: str) -> Tuple[bool, str]:
        """检查图像质量并返回是否合格及原因"""
        try:
            # 检查文件大小
            file_size = os.path.getsize(image_path)
            if file_size < self.config.min_file_size:
                return False, f"文件过小: {file_size}字节"
            
            # 检查文件扩展名
            if Path(image_path).suffix.lower() not in self.valid_extensions:
                return False, "不支持的文件格式"
            
            # 检查图像是否损坏（包括无效EXIF）
            if self.is_corrupted_image(image_path):
                return False, "图像文件损坏或包含无效EXIF数据"
            
            # 使用OpenCV读取图像
            img_array = cv2.imread(image_path)
            if img_array is None:
                return False, "无法读取图像"
            
            # 检查图像尺寸
            height, width = img_array.shape[:2]
            if min(height, width) < self.config.min_dimension:
                return False, f"图像尺寸过小: {width}x{height}"
            
            # 检查通道数
            channels = img_array.shape[2] if len(img_array.shape) == 3 else 1
            if channels != self.config.required_channels:
                return False, f"通道数不正确: {channels}"
            
            # 转换为RGB进行处理
            img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
            
            # 检查亮度
            brightness = self.calculate_brightness(img_rgb)
            if brightness < self.config.min_brightness:
                return False, f"图像过暗: {brightness:.2f}"
            if brightness > self.config.max_brightness:
                return False, f"图像过亮: {brightness:.2f}"
            
            # 检查信息熵
            entropy = self.calculate_entropy(img_rgb)
            if entropy < self.config.entropy_threshold:
                return False, f"信息熵过低: {entropy:.2f}"
            
            return True, "合格"
            
        except Exception as e:
            return False, f"处理错误: {str(e)}"
    
    def process_single_image(self, args: Tuple[str, str, str]) -> Tuple[bool, str, str]:
        """处理单个图像"""
        src_path, dest_clean_path, dest_discard_path = args
        
        try:
            is_valid, reason = self.check_image_quality(src_path)
            
            if is_valid:
                # 复制到清洗后目录
                dest_path = os.path.join(dest_clean_path, os.path.basename(src_path))
                shutil.copy2(src_path, dest_path)
                return True, src_path, "保留"
            else:
                # 复制到废弃目录
                dest_path = os.path.join(dest_discard_path, os.path.basename(src_path))
                shutil.copy2(src_path, dest_path)
                return False, src_path, reason
                
        except Exception as e:
            return False, src_path, f"处理异常: {str(e)}"

def clean_image_dataset(
    source_dir: str,
    clean_dir: str,
    discarded_dir: str,
    config: CleaningConfig = None,
    num_workers: int = None
):
    """
    清洗图片数据集
    
    Args:
        source_dir: 源数据目录
        clean_dir: 清洗后数据目录
        discarded_dir: 废弃图片目录
        config: 清洗配置
        num_workers: 工作进程数
    """
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    
    cleaner = ImageCleaner(config)
    
    # 创建输出目录
    Path(clean_dir).mkdir(parents=True, exist_ok=True)
    Path(discarded_dir).mkdir(parents=True, exist_ok=True)
    
    # 收集所有图片文件
    image_files = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if Path(file).suffix.lower() in cleaner.valid_extensions:
                image_files.append(os.path.join(root, file))
    
    logger.info(f"找到 {len(image_files)} 个图片文件")
    
    # 准备多进程参数
    process_args = []
    for img_path in image_files:
        # 保持原始目录结构
        rel_path = os.path.relpath(img_path, source_dir)
        clean_subdir = os.path.join(clean_dir, os.path.dirname(rel_path))
        discard_subdir = os.path.join(discarded_dir, os.path.dirname(rel_path))
        
        Path(clean_subdir).mkdir(parents=True, exist_ok=True)
        Path(discard_subdir).mkdir(parents=True, exist_ok=True)
        
        process_args.append((img_path, clean_subdir, discard_subdir))
    
    # 使用多进程处理
    kept_count = 0
    discarded_count = 0
    
    with mp.Pool(processes=num_workers) as pool:
        results = list(tqdm(
            pool.imap(cleaner.process_single_image, process_args),
            total=len(process_args),
            desc="清洗图片"
        ))
    
    # 统计结果
    discarded_details = {}
    for is_kept, img_path, reason in results:
        if is_kept:
            kept_count += 1
        else:
            discarded_count += 1
            if reason not in discarded_details:
                discarded_details[reason] = 0
            discarded_details[reason] += 1
    
    # 输出统计信息
    logger.info(f"清洗完成!")
    logger.info(f"保留图片: {kept_count}")
    logger.info(f"废弃图片: {discarded_count}")
    logger.info(f"保留率: {kept_count/len(image_files)*100:.2f}%")
    
    if discarded_details:
        logger.info("废弃原因统计:")
        for reason, count in discarded_details.items():
            logger.info(f"  {reason}: {count}")

def main():
    """使用示例"""
    # 配置参数
    config = CleaningConfig(
        min_brightness=25.0,      # 稍微降低亮度阈值
        max_brightness=230.0,     # 稍微降低最大亮度
        min_file_size=512,        # 最小文件大小
        required_channels=3,      # 需要RGB三通道
        min_dimension=50,         # 最小尺寸
        entropy_threshold=2.0     # 信息熵阈值
    )
    
    # 路径配置
    source_directory = "./aic/train_5000k"      # 替换为您的数据集路径
    clean_directory = "./aic/cleaned_5000kdataset-1"    # 清洗后数据保存路径
    discarded_directory = "./aic/5000kdiscarded_images-1" # 废弃图片保存路径

    # 执行清洗
    clean_image_dataset(
        source_dir=source_directory,
        clean_dir=clean_directory,
        discarded_dir=discarded_directory,
        config=config,
        num_workers=8  # 根据您的CPU核心数调整
    )

if __name__ == "__main__":
    main()