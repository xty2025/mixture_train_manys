"""
Complete Fine-tuning Script updated to:
1) Switch backbone to ViT
2) Clean dataset via CleanVision (optional, graceful fallback)
3) Use Grounding DINO for class-aware ROI cropping during augmentation (optional)

Handles datasets with only a train folder.
"""

import os
import warnings
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageFile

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

from datasets import load_dataset, DatasetDict, concatenate_datasets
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
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        # PyTorch 2.0+
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')
    except Exception:
        pass

# ============================================================================
# CONFIGURATION
# ============================================================================

############################################
# Dataset configuration
############################################iIYDIl4tclp88MjVpkPW
DATA_DIR = "./aic/cleaned_5000kdataset-1"  # Your train folder path
VALIDATION_SPLIT = 0.2  # 20% for validation

# Cleaning configuration (CleanVision)
USE_CLEANVISION = False           # If True, attempt to run CleanVision to drop problematic images

# 不使用 Grounding DINO，改用快速随机裁剪方案

# Model configuration (switch to ViT)
# Example choices: "google/vit-base-patch16-224-in21k", "google/vit-large-patch16-224-in21k"
MODEL_NAME = "facebook/dinov2-large-imagenet1k-1-layer"
NUM_LABELS = None  # Will be auto-detected from dataset

# Training configuration
OUTPUT_DIR = "./dinov2-large-imagenet1k-1-layer-1025-original"
LEARNING_RATE = 2e-5
BATCH_SIZE = 32
NUM_EPOCHS = 30
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
IMAGE_SIZE = 224

# Hardware configuration
USE_FP16 = True  # Set to False if GPU doesn't support mixed precision
NUM_WORKERS = 10

os.environ["WANDB_PROJECT"]="aicomp"

# save your trained model checkpoint to wandb
os.environ["WANDB_LOG_CHECKPOINT"]="true"

# turn off watch to log faster
os.environ["WANDB_WATCH"]="false"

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

good_image_paths_set = None
if USE_CLEANVISION:
    try:
        print("Attempting CleanVision scan...")
        from cleanvision import Imagelab  # type: ignore
        import pandas as pd  # noqa: F401

        # Gather all image paths (used for robust set operations later)
        image_paths = _collect_image_paths(DATA_DIR)
        if len(image_paths) == 0:
            print("[CleanVision] No images found to scan; skipping.")
        else:
            # New API: initialize via `data_path` (folder of images)
            lab = Imagelab(data_path=DATA_DIR)
            lab.find_issues()

            # Use documented attributes: `imagelab.issues` is a DataFrame indexed by image file paths
            issues_df = getattr(lab, "issues", None)
            if issues_df is None or len(issues_df) == 0:
                print("[CleanVision] No issues dataframe available; skipping filtering.")
            else:
                # Columns like: is_dark_issue, is_blurry_issue, ...
                is_cols = [c for c in issues_df.columns if isinstance(c, str) and c.startswith("is_") and c.endswith("_issue")]
                if not is_cols:
                    print("[CleanVision] No boolean issue columns found; skipping filtering.")
                else:
                    mask = issues_df[is_cols].astype(bool).any(axis=1)
                    bad_index = issues_df.index[mask]

                    def _norm(p: str) -> str:
                        # Paths may already be absolute (docs show absolute), normalize to be safe
                        if not os.path.isabs(p):
                            p = os.path.join(DATA_DIR, p)
                        return os.path.normpath(os.path.abspath(p))

                    bad_paths = set(_norm(str(p)) for p in bad_index.tolist())
                    all_paths = set(os.path.normpath(os.path.abspath(p)) for p in image_paths)
                    good_image_paths_set = all_paths - bad_paths
                    print(f"[CleanVision] Filtered out {len(bad_paths)} problematic images; kept {len(good_image_paths_set)}")
    except Exception as e:
        print(f"[CleanVision] Scan failed or not installed, skipping cleaning. Reason: {e}")

# Load dataset from train folder
# Expected structure:
# train/
#   class1/
#     img1.jpg
#     img2.jpg
#   class2/
#     img1.jpg
#   ...

dataset = load_dataset("imagefolder", data_dir=DATA_DIR)

if good_image_paths_set is not None:
    # Attach path for filtering, then filter
    def _add_path(example):
        img = example["image"]
        path = getattr(img, "filename", None)
        example["__path"] = path
        return example
    dataset = dataset.map(_add_path)
    before_len = len(dataset['train'])
    dataset = dataset.filter(lambda x: (x.get("__path") in good_image_paths_set) if x.get("__path") is not None else True)
    after_len = len(dataset['train'])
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
_train_labels = ds_train["label"]
_label_counts = _Counter(_train_labels)
_total_samples = sum(_label_counts.values()) if _label_counts else 0
class_weights = None
if _total_samples > 0:
    # Inverse-frequency weights: w_i = N / n_i; guard zero with max(1, n_i)
    _weights = [(_total_samples / max(1, _label_counts.get(i, 0))) for i in range(NUM_LABELS)]
    # Optional normalization to keep average weight ~ 1.0 (stable loss scale)
    _weights_tensor = torch.tensor(_weights, dtype=torch.float32)
    class_weights = _weights_tensor / (_weights_tensor.mean() + 1e-12)
    print("Computed class weights (normalized):")
    print(class_weights.tolist()[: min(10, len(class_weights))], "..." if len(class_weights) > 10 else "")
else:
    print("[WARN] Could not compute class weights (empty training set?) — proceeding without.")

# ============================================================================
# STEP 2: LOAD MODEL AND FEATURE EXTRACTOR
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
model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label={str(i): label for i, label in enumerate(class_names)},
    label2id={label: str(i) for i, label in enumerate(class_names)},
    ignore_mismatched_sizes=True
)
print(f"Model loaded with {NUM_LABELS} output classes")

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

def train_transforms(examples):
    """
    Apply augmentation for training data
    Includes random flips, rotations, and color jittering for better generalization
    """
    images = [img.convert("RGB") for img in examples['image']]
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
    images = [img.convert("RGB") for img in examples['image']]
    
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
    return TrainingArguments(**kwargs)

training_args = _build_training_arguments(
    output_dir=OUTPUT_DIR,
    report_to="wandb",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    lr_scheduler_type="cosine",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=NUM_EPOCHS,
    weight_decay=WEIGHT_DECAY,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,
    logging_dir=f'{OUTPUT_DIR}/logs',
    logging_steps=50,
    logging_strategy="steps",
    remove_unused_columns=False,
    push_to_hub=False,
    warmup_ratio=WARMUP_RATIO,
    fp16=USE_FP16,
    dataloader_num_workers=NUM_WORKERS,
    label_smoothing_factor=0.1,
    optim="adamw_torch",
    save_total_limit=3,  # Keep only 3 best checkpoints
    seed=42,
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
# STEP 6: CREATE TRAINER AND START TRAINING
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
        logits = outputs.logits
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

print("Trainer initialized successfully")
print(f"Total training steps: {len(train_dataset) // BATCH_SIZE * NUM_EPOCHS}")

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
trainer.save_model(final_model_path)
image_processor.save_pretrained(final_model_path)

print(f"✓ Model saved to: {final_model_path}")
print(f"✓ Feature extractor saved to: {final_model_path}")

# ============================================================================
# STEP 9: INFERENCE EXAMPLE
# ============================================================================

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
    logits = outputs.logits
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
        logits = outputs.logits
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

import json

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
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ Training summary saved to: {summary_path}")
