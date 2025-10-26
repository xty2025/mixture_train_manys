import os
import io
import pickle
import time
import warnings
import argparse
import math
import json
from sklearn.discriminant_analysis import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import shutil
from pathlib import Path
from PIL import Image, ImageFile
from tqdm import tqdm
ImageFile.LOAD_TRUNCATED_IMAGES = True
# Suppress DecompressionBombWarning for large images
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings('ignore', category=Image.DecompressionBombWarning)
"""
Hugging Face 国内镜像设置：无法访问 huggingface.co 时启用 hf-mirror.com。
可通过环境变量或下方开关控制。
"""
USE_HF_MIRROR = True
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
if USE_HF_MIRROR:
    os.environ.setdefault("HF_ENDPOINT", HF_MIRROR_ENDPOINT)
    # 可选：设置缓存目录，避免重复下载
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.expanduser("~/.cache/huggingface"))
from datasets import load_dataset, DatasetDict, concatenate_datasets, Image as HFImage
from transformers import (
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
    AutoImageProcessor,
)
from torchvision.transforms import (
    Compose, Resize, CenterCrop, RandomHorizontalFlip,
    RandomRotation, ColorJitter, ToTensor, Normalize,
    RandomResizedCrop,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import evaluate
import inspect
# Speed-ups on Ampere+ GPUs
if torch.cuda.is_available():
    try:
        torch.backends.cudnn.conv.fp32_precision = 'tf32'
        torch.backends.cudnn.benchmark = True        # PyTorch 2.0+
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')
    except Exception:
        pass
# ============================================================================
# SENet 注意力模块（新增）
# ============================================================================
class SEBlock(nn.Module):
    """Squeeze-and-Excitation 注意力块"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channel, channel // reduction, bias=True)
        self.fc2 = nn.Linear(channel // reduction, channel, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: [B, C, H, W]
        b, c, h, w = x.size()
        # 全局平均池化
        y = x.mean(dim=(2, 3), keepdim=True)
        y = y.view(b, c)
        # 全连接层进行通道降维和升维
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        # 重塑并应用通道注意力
        y = y.view(b, c, 1, 1)
        return x * y


# ============================================================================
# 卷积特征提取 Stem + DINOv2 混合模型（新增）
# ============================================================================

class ConvStemDINOv2(nn.Module):
    """卷积特征提取 + SE 注意力 + DINOv2 混合模型"""
    def __init__(self, model_name, num_labels, id2label, label2id):
        super().__init__()
        self.num_labels = num_labels
        self.model_name = model_name
        self.id2label = id2label
        self.label2id = label2id
        
        # ========== 卷积 Stem ==========
        self.conv_stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # ========== SE 注意力块 ==========
        self.se_block = SEBlock(channel=256, reduction=16)
        
        # ========== 特征投影 ==========
        self.feature_projection = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # ========== 加载预训练 DINOv2 ==========
        print(f"[Model] Loading pretrained {model_name}...")
        self.dinov2 = torch.hub.load('facebookresearch/dinov2', model_name.split('/')[-1])
        self.dino_dim = self.dinov2.embed_dim
        print(f"[Model] DINOv2 embedding dimension: {self.dino_dim}")
        
        # ========== 分类头 ==========
        self.classifier = nn.Sequential(
            nn.Linear(self.dino_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, num_labels)
        )

    def forward(self, pixel_values=None, **kwargs):
        """支持 HuggingFace 格式输入"""
        if pixel_values is None:
            pixel_values = kwargs.get('x', None)
        
        # 卷积 Stem
        conv_features = self.conv_stem(pixel_values)
        
        # SE 注意力
        se_features = self.se_block(conv_features)
        
        # 特征投影
        projected = self.feature_projection(se_features)
        
        # DINOv2 处理
        dino_output = self.dinov2.forward_features(projected)
        
        if isinstance(dino_output, dict):
            dino_features = dino_output.get('x', dino_output)
        else:
            dino_features = dino_output
        
        if dino_features.dim() == 3:
            global_features = dino_features.mean(dim=1)
        else:
            global_features = dino_features
        
        logits = self.classifier(global_features)
        
        # 返回 HuggingFace 兼容的格式
        class Output:
            def __init__(self, logits):
                self.logits = logits
        
        return Output(logits)

# ============================================================================
# CONFIGURATION
# ============================================================================
############################################
# Dataset configuration
############################################
DATA_DIR = "./aic/train_5000k"  # Relative path to train folder
VALIDATION_SPLIT = 0.2  # 20% for validation
# Cleaning configuration (CleanVision)
USE_CLEANVISION = False          # Default OFF per request: skip CleanVision and run directly
# 不使用 Grounding DINO，改用快速随机裁剪方案
# Model configuration (switch to ViT)
MODEL_NAME = "facebook/dinov2-large-imagenet1k-1-layer"
NUM_LABELS = None  # Will be auto-detected from dataset
# Training configuration (defaults; can be overridden via CLI)
OUTPUT_DIR = "./dinov2-large-imagenet1k-1-layer-1024-3"
LEARNING_RATE = 2e-5
BATCH_SIZE = 30
NUM_EPOCHS = 50
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
IMAGE_SIZE = 224
GRAD_ACCUM_STEPS = 1
GRADIENT_CHECKPOINTING = True
USE_BF16 = False
# Hardware configuration
USE_FP16 = True  # Set to False if GPU doesn't support mixed precision
NUM_WORKERS = 8
os.environ["WANDB_PROJECT"]="aicomp"
# save your trained model checkpoint to wandb
os.environ["WANDB_LOG_CHECKPOINT"]="true"
# turn off watch to log faster
os.environ["WANDB_WATCH"]="false"
# ----------------------------------------------------------------------------
# CLI overrides for quick adaptation to 5000-class datasets
# ----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Fine-tune image classifier (supports large-class datasets e.g., 5000 classes)")
parser.add_argument("--data_dir", type=str, default=DATA_DIR, help="Path to training folder (class subfolders)")
parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR, help="Output directory for checkpoints and logs")
parser.add_argument("--model_name", type=str, default=MODEL_NAME, help="Backbone model name or path")
parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Per-device batch size")
parser.add_argument("--num_epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs")
parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE, help="Learning rate")
parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY, help="Weight decay")
parser.add_argument("--warmup_ratio", type=float, default=WARMUP_RATIO, help="Warmup ratio for scheduler")
parser.add_argument("--image_size", type=int, default=IMAGE_SIZE, help="Input resolution (square)")
parser.add_argument("--num_workers", type=int, default=NUM_WORKERS, help="Number of dataloader workers")
parser.add_argument("--grad_accum_steps", type=int, default=GRAD_ACCUM_STEPS, help="Gradient accumulation steps")
parser.add_argument("--gradient_checkpointing", action="store_true", default=GRADIENT_CHECKPOINTING, help="Enable gradient checkpointing to save memory")
parser.add_argument("--no-gradient_checkpointing", dest="gradient_checkpointing", action="store_false")
parser.add_argument("--use_cleanvision", action="store_true", default=USE_CLEANVISION, help="Enable CleanVision filtering")
parser.add_argument("--no-cleanvision", dest="use_cleanvision", action="store_false")
parser.add_argument("--fp16", action="store_true", default=USE_FP16, help="Use fp16 mixed precision")
parser.add_argument("--no-fp16", dest="fp16", action="store_false")
parser.add_argument("--bf16", action="store_true", default=USE_BF16, help="Use bf16 mixed precision (Ampere+) ")
parser.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", -1)), help="Local rank passed by torch.distributed launchers")
parser.add_argument("--auto_scale_lr", action="store_true", default=False, help="Linearly scale learning rate by world_size")
parser.add_argument("--use_cached_class_weights", action="store_true", default=True, help="Use cached class weights file if available")
parser.add_argument("--recompute_class_weights", action="store_true", default=False, help="Force recomputing class weights and overwrite cache")
parser.add_argument("--class_weights_file", type=str, default=None, help="Path to save/load class weights JSON; default to OUTPUT_DIR/class_stats/class_weights.json")

args = parser.parse_args()

# Apply overrides
DATA_DIR = args.data_dir
OUTPUT_DIR = args.output_dir
MODEL_NAME = args.model_name
BATCH_SIZE = args.batch_size
NUM_EPOCHS = args.num_epochs
LEARNING_RATE = args.learning_rate
WEIGHT_DECAY = args.weight_decay
WARMUP_RATIO = args.warmup_ratio
IMAGE_SIZE = args.image_size
NUM_WORKERS = args.num_workers
GRAD_ACCUM_STEPS = args.grad_accum_steps
GRADIENT_CHECKPOINTING = args.gradient_checkpointing
USE_CLEANVISION = args.use_cleanvision
USE_BF16 = args.bf16
# Avoid enabling both bf16 and fp16 simultaneously
USE_FP16 = args.fp16 and not USE_BF16
# Distributed setup (multi-GPU/DDP)
LOCAL_RANK = args.local_rank
# Detect and sanitize accidental DDP env when not really running distributed.
def _sanitize_distributed_env():
    """
    If process group is not initialized and world_size<=1, clear stray DDP env vars.
    This prevents Accelerate/Transformers from assuming DDP and calling get_world_size().    
    """
    try:
        initialized = dist.is_available() and dist.is_initialized()
    except Exception:
        initialized = False
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if (not initialized) and ws <= 1:
        for k in ["LOCAL_RANK", "RANK", "WORLD_SIZE"]:
            if k in os.environ:
                try:
                    print(f"[DDP] Clearing stray env var {k}={os.environ[k]} (not running distributed)")
                except Exception:
                    pass
                os.environ.pop(k, None)

_sanitize_distributed_env()

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))

RANK = int(os.environ.get("RANK", "0"))
# Only set device if truly in multi-process distributed mode
if LOCAL_RANK >= 0 and torch.cuda.is_available() and WORLD_SIZE > 1:
    torch.cuda.set_device(LOCAL_RANK)
    os.environ.setdefault("LOCAL_RANK", str(LOCAL_RANK))

if args.auto_scale_lr and WORLD_SIZE > 1:
    # Linear scaling rule by number of GPUs; you can adjust to include grad_accum if desired
    scaled_lr = LEARNING_RATE * WORLD_SIZE
    print(f"[LR-SCALE] world_size={WORLD_SIZE}, base_lr={LEARNING_RATE} -> scaled_lr={scaled_lr}")
    LEARNING_RATE = scaled_lr

# Class weights cache path (resolved after OUTPUT_DIR override)
CLASS_WEIGHTS_DIR = os.path.join(OUTPUT_DIR, "class_stats")
os.makedirs(CLASS_WEIGHTS_DIR, exist_ok=True)
CLASS_WEIGHTS_FILE = args.class_weights_file or os.path.join(CLASS_WEIGHTS_DIR, "class_weights.json")

# ============================================================================
# STEP 1: CLEAN (OPTIONAL) AND LOAD/SPLIT DATASET
# ============================================================================

print("="*70)
print("STEP 1: Clean (optional) and Load Dataset")
print("="*70)

def _collect_image_paths(root_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in exts:
                paths.append(os.path.join(dirpath, fn))
    return paths

def _print_resolving_progress(root_dir: str, print_every: int = 5000) -> None:
    """仅打印解析数据文件的计数进度，不改变数据加载方式。"""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    cnt = 0
    root_dir = os.path.abspath(root_dir)
    print(f"[Data] Resolving data files from: {root_dir}")
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in exts:
                cnt += 1
                if cnt % print_every == 0:
                    print(f"  resolved {cnt} files...")
    print(f"[Data] Resolved total files: {cnt}")

def _prepare_cleanvision_rgb_cache(root_dir: str, image_paths: list[str], cache_root: str) -> tuple[str, dict[str, str]]:
    """Create a temporary cache folder where all images are RGB.
    - For non-RGB images, convert and save as RGB.
    - For RGB images, create a symlink to save time/space.
    Returns (cache_dir, cache_to_orig_map).
    """
    cache_dir = os.path.abspath(cache_root)
    os.makedirs(cache_dir, exist_ok=True)
    root_dir = os.path.abspath(root_dir)

    cache_to_orig: dict[str, str] = {}
    converted, linked, errors = 0, 0, 0
    print(f"[CleanVision] Preparing RGB cache at: {cache_dir}")
    for idx, orig in enumerate(image_paths, 1):
        try:
            rel = os.path.relpath(orig, root_dir)
            out_path = os.path.join(cache_dir, rel)
            out_dir = os.path.dirname(out_path)
            os.makedirs(out_dir, exist_ok=True)

            # Decide convert vs symlink
            with Image.open(orig) as im:
                if im.mode != "RGB":
                    rgb = im.convert("RGB")
                    rgb.save(out_path)
                    converted += 1
                else:
                    # Try to symlink; if not supported, fall back to copy
                    try:
                        if os.path.lexists(out_path):
                            os.remove(out_path)
                        os.symlink(orig, out_path)
                    except Exception:
                        shutil.copy2(orig, out_path)
                    linked += 1
            cache_to_orig[os.path.abspath(out_path)] = os.path.abspath(orig)
        except Exception:
            errors += 1
        if idx % 1000 == 0:
            print(f"  processed {idx}/{len(image_paths)} images (converted {converted}, linked {linked}, errors {errors})")
    print(f"[CleanVision] Cache ready: total={len(image_paths)}, converted={converted}, linked={linked}, errors={errors}")
    return cache_dir, cache_to_orig

good_image_paths_set = None
if USE_CLEANVISION:
    # 只运行 CleanVision 扫描；在清洗过程中，若某些图片无法被 CleanVision 处理或被判为问题图，则直接从训练集中剔除。
    # 不做任何清洗前的额外扫描或 PIL 级别的预处理。
    try:
        print("Running CleanVision scan. Images that can't be processed or are flagged will be dropped from training.")
        from cleanvision import Imagelab  # type: ignore

        lab = Imagelab(data_path=DATA_DIR)
        try:
            lab.find_issues()
            issues_df = getattr(lab, "issues", None)
            if issues_df is None or len(issues_df) == 0:
                print("[CleanVision] No issues found or issues dataframe empty. Keeping all images.")
            else:
                # 识别 CleanVision 成功处理的样本集合 processed_abs
                path_col = None
                for candidate in ["image_path", "filepath", "path"]:
                    if candidate in issues_df.columns:
                        path_col = candidate
                        break

                def _to_abs(p: str) -> str:
                    if not os.path.isabs(p):
                        p = os.path.join(DATA_DIR, p)
                    return os.path.normpath(os.path.abspath(p))

                if path_col is not None:
                    processed_abs = set(_to_abs(str(p)) for p in issues_df[path_col].tolist())
                else:
                    # 将 index 视作相对路径
                    processed_abs = set(_to_abs(str(p)) for p in issues_df.index.tolist())

                # 标记为问题的样本集合（仅在 CleanVision 成功处理过的图像里判断）
                is_cols = [c for c in issues_df.columns if isinstance(c, str) and c.startswith("is_") and c.endswith("_issue")]
                if is_cols:
                    mask = issues_df[is_cols].astype(bool).any(axis=1)
                    if path_col is not None:
                        bad_paths = set(_to_abs(str(p)) for p in issues_df.loc[mask, path_col].tolist())
                    else:
                        bad_paths = set(_to_abs(str(p)) for p in issues_df.index[mask].tolist())
                else:
                    bad_paths = set()

                # 训练保留集 = 成功处理 且 未被标记为问题 的样本
                # 注：未出现在 issues_df 中的样本（CleanVision 无法处理/跳过的）将被剔除
                keep_set = (processed_abs - bad_paths)
                print(
                    f"[CleanVision] processed={len(processed_abs)}, bad={len(bad_paths)}, kept={len(keep_set)} (unprocessed are dropped)"
                )

                # 供后续数据集过滤使用
                good_image_paths_set = keep_set
        except Exception as e:
            # 若扫描过程整体失败，无法区分具体问题样本，退化为不清洗直接训练
            print(f"[CleanVision] Scanning failed; skipping cleaning and using all images. Reason: {e}")
    except Exception as e:
        print(f"[CleanVision] Not installed or failed to initialize. Skipping cleaning. Reason: {e}")

# Load dataset from train folder
# Expected structure:
# train/
#   class1/
#     img1.jpg
#     img2.jpg
#   class2/
#     img1.jpg
#   ...

_print_resolving_progress(DATA_DIR, print_every=5000)
dataset = load_dataset("imagefolder", data_dir=DATA_DIR)

# 避免 datasets 的内置解码触发 PIL getexif()（会在部分异常 EXIF 的图片上抛出 TIFF SyntaxError），
# 改为 decode=False，后续我们手动打开并过滤损坏图片。
dataset = dataset.cast_column("image", HFImage(decode=False))

# 先过滤掉无法正常打开的图片（剔除损坏/头错/扩展名伪装等文件）
def _is_valid_image(example):
    obj = example["image"]
    try:
        if isinstance(obj, dict):
            if obj.get("bytes") is not None:
                with Image.open(io.BytesIO(obj["bytes"])) as im:
                    im.verify()
            elif obj.get("path") is not None:
                with Image.open(obj["path"]) as im:
                    im.verify()
            else:
                return False
        elif isinstance(obj, str):
            with Image.open(obj) as im:
                im.verify()
        else:
            # 已经是 PIL.Image 或未知类型，先保留
            return True
        return True
    except Exception:
        return False

before_load = len(dataset['train'])
dataset = dataset.filter(_is_valid_image, num_proc=max(1, os.cpu_count() or 1))
after_load = len(dataset['train'])
print(f"[Data] Filtered invalid images: {before_load} -> {after_load}")

if good_image_paths_set is not None:
    # 仅保留：CleanVision 成功扫描且非问题的（未处理的已被丢弃）
    def _add_path(example):
        img = example["image"]
        # 兼容 decode=False（dict）与已解码的 PIL.Image 两种情况
        path = None
        if isinstance(img, dict):
            path = img.get("path")
        else:
            path = getattr(img, "filename", None)
        # 与 train.py 保持一致：不做路径归一化，直接使用 filename/path
        example["__path"] = path
        return example

    dataset = dataset.map(_add_path)
    before_len = len(dataset['train'])
    dataset = dataset.filter(lambda x: (x.get("__path") in good_image_paths_set) if x.get("__path") is not None else True)
    after_len = len(dataset['train'])
    # 与 train.py 输出保持一致
    print(f"Applied CleanVision filtering at dataset level: {before_len} -> {after_len}")

# Split the train dataset into train and validation
print(f"\nOriginal dataset size: {len(dataset['train'])} samples")

# Split dataset（鲁棒分层切分，兼容清洗后单样本类别）
from collections import Counter
labels_list = dataset['train']['label']
label_counts = Counter(labels_list)
min_count = min(label_counts.values()) if label_counts else 0

eligible_indices = [i for i, y in enumerate(labels_list) if label_counts[y] >= 2]
singleton_indices = [i for i, y in enumerate(labels_list) if label_counts[y] < 2]

if min_count >= 2 and len(set(labels_list)) > 1:
    # 全部类别都满足≥2，可直接分层切分
    train_val_split = dataset['train'].train_test_split(
        test_size=VALIDATION_SPLIT,
        seed=42,
        stratify_by_column="label"
    )
    ds_train, ds_val = train_val_split['train'], train_val_split['test']
else:
    # 仅对满足≥2的类别做分层切分；单样本类别全部留在训练集
    print("[WARN] Some classes have <2 samples. Keeping those singletons in TRAIN only and stratifying the rest.")
    full_train = dataset['train']
    if len(eligible_indices) >= 2:
        ds_eligible = full_train.select(eligible_indices)
        train_val_split = ds_eligible.train_test_split(
            test_size=VALIDATION_SPLIT,
            seed=42,
            stratify_by_column="label"
        )
        ds_train, ds_val = train_val_split['train'], train_val_split['test']
    else:
        # 可分层样本过少，退化为普通随机切分
        split = full_train.train_test_split(test_size=VALIDATION_SPLIT, seed=42)
        ds_train, ds_val = split['train'], split['test']
    if singleton_indices:
        ds_singletons = full_train.select(singleton_indices)
        ds_train = concatenate_datasets([ds_train, ds_singletons])

# Create new dataset dict
dataset = DatasetDict({
    'train': ds_train,
    'validation': ds_val
})

print(f"Training samples: {len(dataset['train'])}")
print(f"Validation samples: {len(dataset['validation'])}")

# Get number of classes
NUM_LABELS = len(dataset['train'].features['label'].names)
class_names = dataset['train'].features['label'].names
print(f"\nNumber of classes: {NUM_LABELS}")
print(f"Classes: {class_names[:10]}..." if len(class_names) > 10 else f"Classes: {class_names}")

# ----------------------------------------------------------------------------
# Compute class weights for imbalanced classes (like another.py)
# ----------------------------------------------------------------------------
from collections import Counter as _Counter
print("\n[Class Weights] Preparing class weights ...")
class_weights = None
used_cached = False

# Try load cached weights if requested
if args.use_cached_class_weights and (not args.recompute_class_weights) and os.path.isfile(CLASS_WEIGHTS_FILE):
    try:
        with open(CLASS_WEIGHTS_FILE, "r") as f:
            cw_payload = json.load(f)
        cw_list = cw_payload.get("class_weights", None)
        if cw_list is not None and len(cw_list) == NUM_LABELS:
            class_weights = torch.tensor(cw_list, dtype=torch.float32)
            used_cached = True
            print(f"[Class Weights] Loaded cached weights from {CLASS_WEIGHTS_FILE}")
        else:
            print(f"[Class Weights] Cache found but invalid length; expected {NUM_LABELS}, got {len(cw_list) if cw_list is not None else 'None'} — will recompute.")
    except Exception as e:
        print(f"[Class Weights] Failed to load cache: {e} — will recompute.")

if class_weights is None:
    print("[Class Weights] Computing class weights from training labels ...")
    _train_labels = ds_train["label"]
    _label_counts = _Counter(_train_labels)
    _total_samples = sum(_label_counts.values()) if _label_counts else 0
    if _total_samples > 0:
        # Inverse-frequency weights: w_i = N / n_i; guard zero with max(1, n_i)
        _weights = [(_total_samples / max(1, _label_counts.get(i, 0))) for i in range(NUM_LABELS)]
        # Optional normalization to keep average weight ~ 1.0 (stable loss scale)
        _weights_tensor = torch.tensor(_weights, dtype=torch.float32)
        class_weights = _weights_tensor / (_weights_tensor.mean() + 1e-12)

        # Print stats for progress/insight
        counts = np.array([_label_counts.get(i, 0) for i in range(NUM_LABELS)], dtype=np.int64)
        nonzero = counts[counts > 0]
        min_c = int(nonzero.min()) if nonzero.size > 0 else 0
        max_c = int(nonzero.max()) if nonzero.size > 0 else 0
        uniq = int((counts > 0).sum())
        print(f"[Class Weights] classes with data: {uniq}/{NUM_LABELS}, min_count={min_c}, max_count={max_c}, imbalance×={(max_c / max(1,min_c)) if min_c>0 else 'inf'}")
        # Show a small sample of weights
        cw_list = class_weights.tolist()
        print("[Class Weights] sample weights:", cw_list[: min(10, len(cw_list))], "..." if len(cw_list) > 10 else "")

        # Save payload to cache for future runs (main process only)
        is_main = (RANK == 0)
        if is_main:
            try:
                payload = {
                    "num_labels": NUM_LABELS,
                    "class_weights": cw_list,
                    "label_counts": {str(i): int(_label_counts.get(i, 0)) for i in range(NUM_LABELS)},
                    "total_samples": int(_total_samples),
                }
                with open(CLASS_WEIGHTS_FILE, "w") as f:
                    json.dump(payload, f, indent=2)
                print(f"[Class Weights] Saved to {CLASS_WEIGHTS_FILE}")
            except Exception as e:
                print(f"[Class Weights] Failed to save weights: {e}")
        try:
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
        except Exception:
            pass
    else:
        print("[WARN] Could not compute class weights (empty training set?) — proceeding without.")

# ============================================================================
# STEP 2: LOAD MODEL AND FEATURE EXTRACTOR (修改：使用混合模型）
# ============================================================================

print("\n" + "="*70)
print("STEP 2: Loading Model and Feature Extractor")
print("="*70)

# Note: use AutoImageProcessor instead of the legacy AutoFeatureExtractor.
# Some model repos (like convnextv2) store their preprocessing config in
# `preprocessor_config.json` and are loaded via AutoImageProcessor. Using the
# AutoFeatureExtractor can raise a ValueError about an unrecognized feature
# extractor type. We'll instantiate the image processor later and use it
# throughout the preprocessing pipeline.

# Load model with custom number of labels
id2label = {i: label for i, label in enumerate(class_names)}
label2id = {label: i for i, label in enumerate(class_names)}

# 使用混合模型替代 AutoModelForImageClassification
model = ConvStemDINOv2(
    model_name=MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id
)

print(f"✓ Model loaded: ConvStem + SE + DINOv2")
print(f"✓ Output classes: {NUM_LABELS}")

# Instantiate the image processor (replacement for legacy feature extractor)
image_processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
print(f"Image processor loaded: {MODEL_NAME}")

# ============================================================================
# STEP 3: DEFINE DATA TRANSFORMATIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 3: Setting Up Data Transformations")
print("="*70)

image_processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

size = (
    image_processor.size["shortest_edge"]
    if isinstance(image_processor.size, dict) and "shortest_edge" in image_processor.size
    else (
        (image_processor.size.get("height", IMAGE_SIZE), image_processor.size.get("width", IMAGE_SIZE))
        if isinstance(image_processor.size, dict) else (IMAGE_SIZE, IMAGE_SIZE)
    )
)

def _to_pil_rgb(obj):
    """将 image 列对象转换为 PIL RGB；支持 decode=False 的 dict 或已解码的 PIL.Image。"""
    if isinstance(obj, Image.Image):
        return obj.convert("RGB")
    if isinstance(obj, dict):
        try:
            if obj.get("bytes") is not None:
                with Image.open(io.BytesIO(obj["bytes"])) as im:
                    return im.convert("RGB")
            if obj.get("path") is not None:
                with Image.open(obj["path"]) as im:
                    return im.convert("RGB")
        except Exception:
            pass
    if isinstance(obj, str) and os.path.exists(obj):
        with Image.open(obj) as im:
            return im.convert("RGB")
    raise ValueError("Unsupported image object for PIL conversion")

def train_transforms(examples):
    """
    Apply augmentation for training data
    Includes random flips, rotations, and color jittering for better generalization
    """
    images = [_to_pil_rgb(img) for img in examples['image']]
    # 不使用 Grounding DINO：改用 RandomResizedCrop 做类无关的随机主干裁剪
    
    # Custom transforms for fine-grained classification
    # Keep augmentation as PIL-level ops and let the feature_extractor
    # handle conversion to tensors and normalization. Avoid calling
    # ToTensor()/Normalize here because that produces tensors with
    # values outside [0, 1] (e.g. [-1, 1]) which can cause errors when
    # downstream code attempts to convert to PIL/uint8.
    transform = Compose([
        RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
        RandomHorizontalFlip(p=0.5),
        RandomRotation(10),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    ])

    images = [transform(img) for img in images]

    # Use image processor for final preprocessing (conversion + normalization)
    inputs = image_processor(images, return_tensors="pt")
    inputs['labels'] = examples['label']
    
    return inputs

def val_transforms(examples):
    """
    Apply transforms for validation data
    Only resize and center crop, no augmentation
    """
    images = [_to_pil_rgb(img) for img in examples['image']]
    
    # 验证集采用较稳健的 Resize+CenterCrop
    transform = Compose([
        Resize(IMAGE_SIZE + 32),
        CenterCrop(IMAGE_SIZE),
    ])
    
    images = [transform(img) for img in images]
    inputs = image_processor(images, return_tensors="pt")
    inputs['labels'] = examples['label']
    
    return inputs

# Apply transforms
train_dataset = dataset['train'].with_transform(train_transforms)
val_dataset = dataset['validation'].with_transform(val_transforms)

print("Data transformations applied successfully")
print(f"  Training: Augmentation enabled (flip, rotation, color jitter)")
print(f"  Validation: Standard preprocessing only")

# ============================================================================
# STEP 4: DEFINE METRICS
# ============================================================================

print("\n" + "="*70)
print("STEP 4: Setting Up Evaluation Metrics")
print("="*70)

# Load metrics
accuracy_metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    """
    Compute metrics for evaluation
    Returns accuracy, F1, precision, and recall
    """
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_metric.compute(predictions=predictions, references=labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    
    return {
        'accuracy': accuracy['accuracy'],
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

print("Metrics configured: accuracy, F1, precision, recall")

# ============================================================================
# STEP 5: CONFIGURE TRAINING ARGUMENTS
# ============================================================================

print("\n" + "="*70)
print("STEP 5: Configuring Training Arguments")
print("="*70)

def _build_training_arguments(**kwargs):
    """Build TrainingArguments with compatibility for different HF versions.
    Maps evaluation_strategy->eval_strategy when needed.
    """
    try:
        params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    except Exception:
        params = set()
    # Backward compatibility: some versions use 'eval_strategy'
    if (
        'evaluation_strategy' in kwargs
        and 'evaluation_strategy' not in params
        and 'eval_strategy' in params
    ):
        kwargs['eval_strategy'] = kwargs.pop('evaluation_strategy')
    # Drop any keys not supported by this transformers version (defensive)
    filtered = {k: v for k, v in kwargs.items() if (k in params)}
    return TrainingArguments(**filtered)

_ddp_kwargs = {}
if WORLD_SIZE > 1:
    _ddp_kwargs.update({
        "ddp_backend": "nccl",
        "ddp_find_unused_parameters": False,
    })
else:
    print("[DDP] Single-process run detected (WORLD_SIZE<=1). Skipping DDP-related args.")

training_args = _build_training_arguments(
    output_dir=OUTPUT_DIR,
    report_to="wandb",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    lr_scheduler_type="cosine",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    num_train_epochs=NUM_EPOCHS,
    weight_decay=WEIGHT_DECAY,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,
    logging_dir=f'{OUTPUT_DIR}/logs',
    logging_steps=50,
    logging_strategy="steps",
    log_on_each_node=False,
    remove_unused_columns=False,
    push_to_hub=False,
    warmup_ratio=WARMUP_RATIO,
    fp16=USE_FP16,
    bf16=USE_BF16,
    gradient_checkpointing=GRADIENT_CHECKPOINTING,
    dataloader_num_workers=NUM_WORKERS,
    dataloader_pin_memory=True,
    dataloader_persistent_workers=True,
    label_smoothing_factor=0.1,
    optim="adamw_torch",
    save_total_limit=3,  # Keep only 3 best checkpoints
    seed=42,
    **_ddp_kwargs,
)

print("Training configuration:")
print(f"  Output directory: {OUTPUT_DIR}")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Learning rate: {LEARNING_RATE}")
print(f"  Epochs: {NUM_EPOCHS}")
print(f"  Weight decay: {WEIGHT_DECAY}")
print(f"  Warmup ratio: {WARMUP_RATIO}")
print(f"  Mixed precision (FP16): {USE_FP16}")
print(f"  Number of workers: {NUM_WORKERS}")

# ============================================================================
# STEP 5.5: 训练 SVM + RandomForest 分类头（修复版本）
# ============================================================================

print("\n" + "="*70)
print("STEP 5.5: Training SVM + RandomForest Classification Heads")
print("="*70)

# 创建特征提取函数
def extract_features_for_svm_rf(dataloader, model, device, desc="Extracting"):
    """批量提取特征用于 SVM/RF 训练"""
    all_features = []
    all_labels = []
    
    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=desc, disable=(RANK != 0)):
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            
            # 获取特征（通过卷积 stem 和 DINOv2）
            conv_features = model.conv_stem(pixel_values)
            se_features = model.se_block(conv_features)
            projected = model.feature_projection(se_features)
            
            # DINOv2 处理
            dino_output = model.dinov2.forward_features(projected)
            
            if isinstance(dino_output, dict):
                features = dino_output.get('x', dino_output)
            else:
                features = dino_output
            
            # 平均池化得到全局特征
            if features.dim() == 3:
                features = features.mean(dim=1)  # [B, 1024]
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    return all_features, all_labels

# 仅主进程执行特征提取和 SVM/RF 训练
if RANK == 0:
    device_svm = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device_svm)
    
    print("[SVM/RF] Extracting training set features...")
    try:
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True
        )
        train_features, train_labels_svm = extract_features_for_svm_rf(
            train_dataloader, model, device_svm, desc="Training features"
        )
    except Exception as e:
        print(f"[ERROR] Failed to extract training features: {e}")
        train_features, train_labels_svm = None, None
    
    if train_features is not None:
        print("[SVM/RF] Extracting validation set features...")
        try:
            val_dataloader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=True
            )
            val_features, val_labels_svm = extract_features_for_svm_rf(
                val_dataloader, model, device_svm, desc="Validation features"
            )
        except Exception as e:
            print(f"[ERROR] Failed to extract validation features: {e}")
            val_features, val_labels_svm = None, None
        
        if val_features is not None:
            print(f"[SVM/RF] Training features shape: {train_features.shape}")
            print(f"[SVM/RF] Validation features shape: {val_features.shape}")
            
            # 特征归一化
            print("[SVM/RF] Normalizing features...")
            scaler = StandardScaler()
            train_features_scaled = scaler.fit_transform(train_features)
            val_features_scaled = scaler.transform(val_features)
            
            try:
                # 训练 SVM
                print("[SVM/RF] Training SVM classifier...")
                start_time = time.time()
                svm_model = SVC(
                    kernel='rbf',
                    C=1.0,
                    gamma='scale',
                    probability=True,
                    random_state=42,
                    verbose=0
                )
                svm_model.fit(train_features_scaled, train_labels_svm)
                svm_time = time.time() - start_time
                print(f"  ✓ SVM training completed in {svm_time:.2f}s")
                
                # 评估 SVM
                svm_preds = svm_model.predict(val_features_scaled)
                svm_accuracy = accuracy_score(val_labels_svm, svm_preds)
                print(f"  ✓ SVM Validation Accuracy: {svm_accuracy*100:.2f}%")
            except Exception as e:
                print(f"[ERROR] SVM training failed: {e}")
                svm_model, svm_accuracy = None, 0.0
            
            try:
                # 训练 RandomForest
                print("[SVM/RF] Training RandomForest classifier...")
                start_time = time.time()
                rf_model = RandomForestClassifier(
                    n_estimators=200,
                    max_depth=30,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                    verbose=0
                )
                rf_model.fit(train_features_scaled, train_labels_svm)
                rf_time = time.time() - start_time
                print(f"  ✓ RandomForest training completed in {rf_time:.2f}s")
                
                # 评估 RandomForest
                rf_preds = rf_model.predict(val_features_scaled)
                rf_accuracy = accuracy_score(val_labels_svm, rf_preds)
                print(f"  ✓ RandomForest Validation Accuracy: {rf_accuracy*100:.2f}%")
            except Exception as e:
                print(f"[ERROR] RandomForest training failed: {e}")
                rf_model, rf_accuracy = None, 0.0
            
            # 集成预测（加权投票）
            if svm_model is not None and rf_model is not None:
                print("[SVM/RF] Computing ensemble predictions...")
                ensemble_preds = np.zeros_like(svm_preds)
                for i in range(len(svm_preds)):
                    svm_prob = svm_model.predict_proba(val_features_scaled[i:i+1])[0]
                    rf_prob = rf_model.predict_proba(val_features_scaled[i:i+1])[0]
                    ensemble_prob = 0.5 * svm_prob + 0.5 * rf_prob
                    ensemble_preds[i] = np.argmax(ensemble_prob)
                
                ensemble_accuracy = accuracy_score(val_labels_svm, ensemble_preds)
                print(f"  ✓ Ensemble Accuracy: {ensemble_accuracy*100:.2f}%")
                
                # 保存 SVM 和 RandomForest 模型
                svm_rf_dir = os.path.join(OUTPUT_DIR, "svm_rf_heads")
                os.makedirs(svm_rf_dir, exist_ok=True)
                
                svm_path = os.path.join(svm_rf_dir, "svm_head.pkl")
                rf_path = os.path.join(svm_rf_dir, "rf_head.pkl")
                scaler_path = os.path.join(svm_rf_dir, "feature_scaler.pkl")
                
                with open(svm_path, 'wb') as f:
                    pickle.dump(svm_model, f)
                with open(rf_path, 'wb') as f:
                    pickle.dump(rf_model, f)
                with open(scaler_path, 'wb') as f:
                    pickle.dump(scaler, f)
                
                print(f"\n[SVM/RF] Results Summary:")
                print(f"  SVM Accuracy:       {svm_accuracy*100:.2f}%")
                print(f"  RandomForest Acc:   {rf_accuracy*100:.2f}%")
                print(f"  Ensemble Accuracy:  {ensemble_accuracy*100:.2f}%")
                print(f"  Models saved to:    {svm_rf_dir}")
                
                # 保存汇总结果
                svm_rf_summary = {
                    "svm_accuracy": float(svm_accuracy),
                    "rf_accuracy": float(rf_accuracy),
                    "ensemble_accuracy": float(ensemble_accuracy),
                    "num_classes": NUM_LABELS,
                    "feature_dim": train_features.shape[1],
                    "training_samples": len(train_features),
                    "validation_samples": len(val_features),
                }
                
                with open(os.path.join(svm_rf_dir, "svm_rf_results.json"), 'w') as f:
                    json.dump(svm_rf_summary, f, indent=2)
            else:
                print("[WARN] SVM or RandomForest training failed. Skipping ensemble.")

# 多进程同步（等待主进程完成 SVM/RF 训练）
try:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
except Exception:
    pass

print("[SVM/RF] Feature extraction and model training completed.\n")

# ============================================================================
# STEP 6: CREATE TRAINER AND START TRAINING (修改：兼容新模型输出格式）
# ============================================================================

print("\n" + "="*70)
print("STEP 6: Initializing Trainer")
print("="*70)

# Custom Trainer to apply weighted cross-entropy with label smoothing
class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, label_smoothing=0.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if class_weights is not None and not isinstance(class_weights, torch.Tensor):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.class_weights = class_weights
        self.label_smoothing = float(label_smoothing) if label_smoothing is not None else 0.0

    # Accept extra args added by newer Transformers versions (e.g., num_items_in_batch)
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        # Remove labels from inputs to avoid model computing its own loss
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        
        # 兼容新模型的 logits 访问
        if hasattr(outputs, 'logits'):
            logits = outputs.logits
        else:
            logits = outputs
        
        if labels.dtype != torch.long:
            labels = labels.long()
        cw = self.class_weights
        if cw is not None:
            cw = cw.to(logits.device)
        loss = F.cross_entropy(
            logits,
            labels,
            weight=cw,
            label_smoothing=self.label_smoothing
        )
        return (loss, outputs) if return_outputs else loss

# Initialize Trainer (weighted CE + label smoothing like another.py)
trainer = WeightedTrainer(
    class_weights=class_weights,
    label_smoothing=training_args.label_smoothing_factor,
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

# Optionally enable gradient checkpointing on the model to save memory
try:
    if getattr(training_args, "gradient_checkpointing", False) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
except Exception:
    pass

print("Trainer initialized successfully")
try:
    updates_per_epoch = math.ceil(len(train_dataset) / max(1, (BATCH_SIZE * GRAD_ACCUM_STEPS)))
    total_updates = updates_per_epoch * NUM_EPOCHS
    print(f"Total optimizer update steps: {total_updates} (accumulation: {GRAD_ACCUM_STEPS})")
except Exception:
    pass

# Start training
print("\n" + "="*70)
print("STARTING TRAINING")
print("="*70)
print("This may take a while depending on your dataset size and hardware...\n")

try:
    train_result = trainer.train()
    
    # Print training results
    print("\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"Training loss: {train_result.training_loss:.4f}")
    print(f"Training runtime: {train_result.metrics['train_runtime']:.2f} seconds")
    print(f"Training samples/second: {train_result.metrics['train_samples_per_second']:.2f}")
    print(f"Training steps/second: {train_result.metrics['train_steps_per_second']:.2f}")
    
except Exception as e:
    print(f"\n❌ Training failed with error: {e}")
    raise

# ============================================================================
# STEP 7: EVALUATE ON VALIDATION SET
# ============================================================================

print("\n" + "="*70)
print("STEP 7: Final Evaluation on Validation Set")
print("="*70)

eval_results = trainer.evaluate()

print("\n" + "="*70)
print("EVALUATION RESULTS")
print("="*70)
for key, value in eval_results.items():
    if isinstance(value, float):
        print(f"  {key}: {value:.4f}")
    else:
        print(f"  {key}: {value}")

# ============================================================================
# STEP 8: SAVE MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 8: Saving Final Model")
print("="*70)

final_model_path = f"{OUTPUT_DIR}/final"
if trainer.is_world_process_zero():
    trainer.save_model(final_model_path)
    image_processor.save_pretrained(final_model_path)

    print(f"✓ Model saved to: {final_model_path}")
    print(f"✓ Feature extractor saved to: {final_model_path}")

    # Save class mapping for downstream 5000-class inference
    try:
        mapping_path = os.path.join(final_model_path, "class_mapping.json")
        with open(mapping_path, "w") as f:
            json.dump({"id2label": id2label, "label2id": label2id}, f, ensure_ascii=False, indent=2)
        print(f"✓ Class mapping saved to: {mapping_path}")
    except Exception as e:
        print(f"[WARN] Failed to save class mapping: {e}")
    try:
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    except Exception:
        pass

# ============================================================================
# STEP 9: INFERENCE EXAMPLE
# ============================================================================

if trainer.is_world_process_zero():
    print("\n" + "="*70)


    print("STEP 9: Inference Example")
    print("="*70)

    # Test on a sample from validation set
    sample_idx = 0
    sample = dataset['validation'][sample_idx]
    sample_image = sample['image']
    true_label = sample['label']
    true_class_name = class_names[true_label]

    print(f"Testing on validation sample {sample_idx}")
    print(f"True label: {true_class_name} (class {true_label})")

    # Prepare image for inference
    model.eval()
    inputs = image_processor(sample_image, return_tensors="pt")

    # Move to same device as model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Perform inference
    with torch.no_grad():
        outputs = model(**inputs)
        
        # 兼容新模型的 logits 访问
        if hasattr(outputs, 'logits'):
            logits = outputs.logits
        else:
            logits = outputs
        
        probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]
        
        # Get top 5 predictions
        top5_probs, top5_indices = torch.topk(probabilities, k=min(5, NUM_LABELS))

    print("\nTop 5 Predictions:")
    print("-" * 50)
    for i, (prob, idx) in enumerate(zip(top5_probs, top5_indices), 1):
        class_name = class_names[idx.item()]
        confidence = prob.item() * 100
        marker = "✓" if idx.item() == true_label else " "
        print(f"{marker} {i}. {class_name}: {confidence:.2f}%")

# ============================================================================
# STEP 10: INFERENCE FUNCTION FOR NEW IMAGES
# ============================================================================

print("\n" + "="*70)
print("STEP 10: Reusable Inference Function")
print("="*70)

def predict_image(image_path, model, image_processor, class_names, top_k=5):
    """
    Predict class for a new image
    
    Args:
        image_path: Path to image file
        model: Trained model
        image_processor: Image processor (from transformers)
        class_names: List of class names
        top_k: Number of top predictions to return
    
    Returns:
        List of tuples (class_name, confidence)
    """
    # Load and prepare image
    image = Image.open(image_path).convert("RGB")
    inputs = image_processor(image, return_tensors="pt")
    
    # Move to device
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Inference
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        
        # 兼容新模型的 logits 访问
        if hasattr(outputs, 'logits'):
            logits = outputs.logits
        else:
            logits = outputs
        
        probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]
        
        # Get top k predictions
        topk_probs, topk_indices = torch.topk(probabilities, k=min(top_k, len(class_names)))
    
    # Format results
    results = [
        (class_names[idx.item()], prob.item())
        for prob, idx in zip(topk_probs, topk_indices)
    ]
    
    return results

print("Inference function defined: predict_image()")
print("\nUsage example:")
print("  results = predict_image('path/to/image.jpg', model, image_processor, class_names)")
print("  for class_name, confidence in results:")
print("      print(f'{class_name}: {confidence*100:.2f}%')")

# ============================================================================
# SUMMARY
# ============================================================================

if trainer.is_world_process_zero():
    print("\n" + "="*70)
    print("TRAINING PIPELINE COMPLETED!")
    print("="*70)
    print(f"✓ Dataset: {len(dataset['train'])} train, {len(dataset['validation'])} validation")
    print(f"✓ Classes: {NUM_LABELS}")
    print(f"✓ Final validation accuracy: {eval_results['eval_accuracy']*100:.2f}%")
    print(f"✓ Final validation F1 score: {eval_results['eval_f1']:.4f}")
    print(f"✓ Model saved to: {final_model_path}")
    print("\nYou can now use the trained model for inference on new images!")
    print("="*70)

# ============================================================================
# OPTIONAL: SAVE TRAINING SUMMARY TO FILE
# ============================================================================

summary = {
    "model_name": MODEL_NAME,
    "num_classes": NUM_LABELS,
    "class_names": class_names,
    "train_samples": len(dataset['train']),
    "validation_samples": len(dataset['validation']),
    "training_config": {
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "weight_decay": WEIGHT_DECAY,
    },
    "final_results": {
        "train_loss": train_result.training_loss,
        "eval_accuracy": eval_results['eval_accuracy'],
        "eval_f1": eval_results['eval_f1'],
        "eval_precision": eval_results['eval_precision'],
        "eval_recall": eval_results['eval_recall'],
    }
}

summary_path = f"{OUTPUT_DIR}/training_summary.json"
if trainer.is_world_process_zero():
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n✓ Training summary saved to: {summary_path}")

