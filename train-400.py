"""
Complete Fine-tuning Script updated to:
1) Switch backbone to ViT
2) Clean dataset via CleanVision (optional, graceful fallback)
3) Use Grounding DINO for class-aware ROI cropping during augmentation (optional)
4) Add robust error handling for corrupted images during training

Handles datasets with only a train folder.
"""

import os
import warnings
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Suppress DecompressionBombWarning for large images
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings('ignore', category=Image.DecompressionBombWarning)

# Hugging Face 国内镜像设置
USE_HF_MIRROR = True
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
if USE_HF_MIRROR:
    os.environ.setdefault("HF_ENDPOINT", HF_MIRROR_ENDPOINT)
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
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')
    except Exception:
        pass

# ============================================================================
# CONFIGURATION
# ============================================================================

############################################
# Dataset configuration
############################################
DATA_DIR = "./aic/cleaned_5000kdataset-1"  # Relative path to train folder
VALIDATION_SPLIT = 0.2

# Cleaning configuration (CleanVision)
USE_CLEANVISION = False

# Model configuration
MODEL_NAME = "facebook/dinov2-large-imagenet1k-1-layer"
NUM_LABELS = None

# Training configuration
OUTPUT_DIR = "./dinov2-large-imagenet1k-1-layer-1024-1"
LEARNING_RATE = 2e-5
BATCH_SIZE = 32
NUM_EPOCHS = 30
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
IMAGE_SIZE = 224

# Hardware configuration
USE_FP16 = True
NUM_WORKERS = 12

os.environ["WANDB_PROJECT"] = "aicomp"
os.environ["WANDB_LOG_CHECKPOINT"] = "true"
os.environ["WANDB_WATCH"] = "false"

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
        from cleanvision import Imagelab
        import pandas as pd

        image_paths = _collect_image_paths(DATA_DIR)
        if len(image_paths) == 0:
            print("[CleanVision] No images found to scan; skipping.")
        else:
            lab = Imagelab(data_path=DATA_DIR)
            lab.find_issues()

            issues_df = getattr(lab, "issues", None)
            if issues_df is None or len(issues_df) == 0:
                print("[CleanVision] No issues dataframe available; skipping filtering.")
            else:
                is_cols = [c for c in issues_df.columns if isinstance(c, str) and c.startswith("is_") and c.endswith("_issue")]
                if not is_cols:
                    print("[CleanVision] No boolean issue columns found; skipping filtering.")
                else:
                    mask = issues_df[is_cols].astype(bool).any(axis=1)
                    bad_index = issues_df.index[mask]

                    def _norm(p: str) -> str:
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
dataset = load_dataset("imagefolder", data_dir=DATA_DIR)

if good_image_paths_set is not None:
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

print(f"\nOriginal dataset size: {len(dataset['train'])} samples")

# Split dataset（鲁棒分层切分，兼容清洗后单样本类别）
from collections import Counter
labels_list = dataset['train']['label']
label_counts = Counter(labels_list)
min_count = min(label_counts.values()) if label_counts else 0

eligible_indices = [i for i, y in enumerate(labels_list) if label_counts[y] >= 2]
singleton_indices = [i for i, y in enumerate(labels_list) if label_counts[y] < 2]

if min_count >= 2 and len(set(labels_list)) > 1:
    train_val_split = dataset['train'].train_test_split(
        test_size=VALIDATION_SPLIT,
        seed=42,
        stratify_by_column="label"
    )
    ds_train, ds_val = train_val_split['train'], train_val_split['test']
else:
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

# Compute class weights for imbalanced classes
from collections import Counter as _Counter
_train_labels = ds_train["label"]
_label_counts = _Counter(_train_labels)
_total_samples = sum(_label_counts.values()) if _label_counts else 0
class_weights = None
if _total_samples > 0:
    _weights = [(_total_samples / max(1, _label_counts.get(i, 0))) for i in range(NUM_LABELS)]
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

model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label={str(i): label for i, label in enumerate(class_names)},
    label2id={label: str(i) for i, label in enumerate(class_names)},
    ignore_mismatched_sizes=True
)
print(f"Model loaded with {NUM_LABELS} output classes")

image_processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
print(f"Image processor loaded: {MODEL_NAME}")

# ============================================================================
# STEP 3: DEFINE ROBUST DATA TRANSFORMATIONS WITH ERROR HANDLING
# ============================================================================

print("\n" + "="*70)
print("STEP 3: Setting Up Robust Data Transformations with Error Handling")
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

def safe_image_convert(img):
    """Safely convert image to RGB with error handling"""
    try:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        return img
    except Exception as e:
        print(f"Warning: Failed to convert image to RGB: {e}")
        # Create a blank image as fallback
        return Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), color='gray')

def robust_train_transforms(examples):
    """
    Apply augmentation for training data with robust error handling
    """
    processed_images = []
    processed_labels = []
    skipped_count = 0
    
    for img, label in zip(examples['image'], examples['label']):
        try:
            # Safely convert to RGB
            img_rgb = safe_image_convert(img)
            
            # Apply transforms with error handling
            try:
                transform = Compose([
                    RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
                    RandomHorizontalFlip(p=0.5),
                    RandomRotation(10),
                    ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                ])
                img_transformed = transform(img_rgb)
                processed_images.append(img_transformed)
                processed_labels.append(label)
            except Exception as transform_error:
                print(f"Warning: Transform failed for image, using original: {transform_error}")
                # Use original image as fallback
                processed_images.append(img_rgb)
                processed_labels.append(label)
                
        except Exception as e:
            print(f"Warning: Skipping corrupted image: {e}")
            skipped_count += 1
            continue
    
    if skipped_count > 0:
        print(f"Skipped {skipped_count} corrupted images in this batch")
    
    if len(processed_images) == 0:
        # Return empty batch if all images are corrupted
        print("Warning: Entire batch contained corrupted images")
        return {'pixel_values': torch.zeros(0, 3, IMAGE_SIZE, IMAGE_SIZE), 'labels': torch.tensor([])}
    
    # Use image processor for final preprocessing
    inputs = image_processor(processed_images, return_tensors="pt")
    inputs['labels'] = processed_labels
    
    return inputs

def robust_val_transforms(examples):
    """
    Apply transforms for validation data with robust error handling
    """
    processed_images = []
    processed_labels = []
    skipped_count = 0
    
    for img, label in zip(examples['image'], examples['label']):
        try:
            # Safely convert to RGB
            img_rgb = safe_image_convert(img)
            
            # Apply validation transforms
            try:
                transform = Compose([
                    Resize(IMAGE_SIZE + 32),
                    CenterCrop(IMAGE_SIZE),
                ])
                img_transformed = transform(img_rgb)
                processed_images.append(img_transformed)
                processed_labels.append(label)
            except Exception as transform_error:
                print(f"Warning: Validation transform failed, using resized original: {transform_error}")
                # Simple resize as fallback
                img_fallback = img_rgb.resize((IMAGE_SIZE, IMAGE_SIZE))
                processed_images.append(img_fallback)
                processed_labels.append(label)
                
        except Exception as e:
            print(f"Warning: Skipping corrupted validation image: {e}")
            skipped_count += 1
            continue
    
    if skipped_count > 0:
        print(f"Skipped {skipped_count} corrupted validation images in this batch")
    
    if len(processed_images) == 0:
        print("Warning: Entire validation batch contained corrupted images")
        return {'pixel_values': torch.zeros(0, 3, IMAGE_SIZE, IMAGE_SIZE), 'labels': torch.tensor([])}
    
    inputs = image_processor(processed_images, return_tensors="pt")
    inputs['labels'] = processed_labels
    
    return inputs

# Apply robust transforms
train_dataset = dataset['train'].with_transform(robust_train_transforms)
val_dataset = dataset['validation'].with_transform(robust_val_transforms)

print("Robust data transformations applied successfully")
print(f"  Training: Augmentation enabled with error handling")
print(f"  Validation: Standard preprocessing with error handling")

# ============================================================================
# STEP 4: DEFINE METRICS
# ============================================================================

print("\n" + "="*70)
print("STEP 4: Setting Up Evaluation Metrics")
print("="*70)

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
    """Build TrainingArguments with compatibility for different HF versions."""
    try:
        params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    except Exception:
        params = set()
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
    save_total_limit=3,
    seed=42,
    # Add robust training settings
    dataloader_pin_memory=False,  # Reduce memory pressure
    dataloader_prefetch_factor=2,  # Balance memory and speed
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
# STEP 6: CREATE ROBUST TRAINER AND START TRAINING
# ============================================================================

print("\n" + "="*70)
print("STEP 6: Initializing Robust Trainer")
print("="*70)

class RobustWeightedTrainer(Trainer):
    def __init__(self, class_weights=None, label_smoothing=0.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if class_weights is not None and not isinstance(class_weights, torch.Tensor):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.class_weights = class_weights
        self.label_smoothing = float(label_smoothing) if label_smoothing is not None else 0.0
        self.corrupted_samples_skipped = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        # Skip empty batches (all images corrupted)
        if inputs['pixel_values'].shape[0] == 0:
            self.corrupted_samples_skipped += 1
            if self.corrupted_samples_skipped % 100 == 0:
                print(f"Warning: Skipped {self.corrupted_samples_skipped} empty batches due to corrupted images")
            # Return zero loss for empty batches
            if return_outputs:
                return torch.tensor(0.0, requires_grad=True), None
            return torch.tensor(0.0, requires_grad=True)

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

# Initialize Robust Trainer
trainer = RobustWeightedTrainer(
    class_weights=class_weights,
    label_smoothing=training_args.label_smoothing_factor,
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

print("Robust Trainer initialized successfully")
print(f"Total training steps: {len(train_dataset) // BATCH_SIZE * NUM_EPOCHS}")

# Start training
print("\n" + "="*70)
print("STARTING ROBUST TRAINING")
print("="*70)
print("Training will continue even if some images are corrupted...\n")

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
# STEP 9: INFERENCE EXAMPLE WITH ERROR HANDLING
# ============================================================================

print("\n" + "="*70)
print("STEP 9: Robust Inference Example")
print("="*70)

def robust_predict_image(image_path, model, image_processor, class_names, top_k=5):
    """
    Robust prediction function with error handling
    """
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = image_processor(image, return_tensors="pt")
        
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        model.eval()
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]
            
            topk_probs, topk_indices = torch.topk(probabilities, k=min(top_k, len(class_names)))
        
        results = [
            (class_names[idx.item()], prob.item())
            for prob, idx in zip(topk_probs, topk_indices)
        ]
        return results
        
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return [("Error", 0.0)]

# Test on a sample from validation set
sample_idx = 0
try:
    sample = dataset['validation'][sample_idx]
    sample_image = sample['image']
    true_label = sample['label']
    true_class_name = class_names[true_label]

    print(f"Testing on validation sample {sample_idx}")
    print(f"True label: {true_class_name} (class {true_label})")

    # Use robust prediction
    if hasattr(sample_image, 'filename'):
        results = robust_predict_image(sample_image.filename, model, image_processor, class_names)
    else:
        print("Cannot get image path, skipping inference test")
        results = []

    print("\nTop 5 Predictions:")
    print("-" * 50)
    for i, (class_name, confidence) in enumerate(results, 1):
        marker = "✓" if class_name == true_class_name else " "
        print(f"{marker} {i}. {class_name}: {confidence*100:.2f}%")
        
except Exception as e:
    print(f"Error during inference test: {e}")

print("\n" + "="*70)
print("ROBUST TRAINING PIPELINE COMPLETED!")
print("="*70)
print(f"✓ Dataset: {len(dataset['train'])} train, {len(dataset['validation'])} validation")
print(f"✓ Classes: {NUM_LABELS}")
print(f"✓ Final validation accuracy: {eval_results['eval_accuracy']*100:.2f}%")
print(f"✓ Final validation F1 score: {eval_results['eval_f1']:.4f}")
print(f"✓ Model saved to: {final_model_path}")
print("\nRobust training completed successfully!")
print("="*70)

# Save training summary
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