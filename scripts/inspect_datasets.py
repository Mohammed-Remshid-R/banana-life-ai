from pathlib import Path
from collections import Counter
import json
import sys
from PIL import Image
import yaml

# ============================================================
# PROJECT PATHS
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RIPENESS_DIR = RAW_DIR / "Banana Ripeness Classification Dataset"
SHELF_LIFE_DIR = RAW_DIR / "Banana Shelf life _150.v1i.yolov8"
TIMESERIES_DIR = RAW_DIR / "banana_ripening_dataset_day0_to_day7"

REPORT_DIR = PROJECT_ROOT / "artifacts" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = REPORT_DIR / "dataset_inspection.json"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

# ============================================================
# GENERAL HELPERS
# ============================================================
def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS

def get_image_files(directory: Path):
    if not directory.exists():
        return []
    return [
        path
        for path in directory.rglob("*")
        if is_image(path)
    ]

def inspect_image(path: Path):
    """
    Returns basic information about an image.
    """
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode
            format_name = img.format
        return {
            "valid": True,
            "width": width,
            "height": height,
            "mode": mode,
            "format": format_name,
        }
    except Exception as exc:
        return {
            "valid": False,
            "error": str(exc),
        }


# ============================================================
# DATASET-SPECIFIC INSPECTION
# ============================================================
def inspect_ripeness_dataset():
    """
    Inspect the Banana Ripeness Classification Dataset.
    Expected structure: train/, valid/, test/ with class subdirectories.
    """
    result = {
        "dataset": "Banana Ripeness Classification Dataset",
        "path": str(RIPENESS_DIR),
        "splits": {},
        "total_images": 0,
        "class_distribution": {},
    }
    
    if not RIPENESS_DIR.exists():
        result["error"] = "Directory not found"
        return result
    
    for split in ["train", "valid", "test"]:
        split_dir = RIPENESS_DIR / split
        if not split_dir.exists():
            result["splits"][split] = {"error": "Split directory not found"}
            continue
        
        split_result = {
            "path": str(split_dir),
            "classes": {},
            "total_images": 0,
        }
        
        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            
            images = get_image_files(class_dir)
            class_name = class_dir.name
            
            class_info = {
                "count": len(images),
                "images": [],
            }
            
            for img_path in images:
                img_info = inspect_image(img_path)
                img_info["path"] = str(img_path.relative_to(PROJECT_ROOT))
                class_info["images"].append(img_info)
            
            split_result["classes"][class_name] = class_info
            split_result["total_images"] += len(images)
            result["class_distribution"][class_name] = result["class_distribution"].get(class_name, 0) + len(images)
        
        result["splits"][split] = split_result
        result["total_images"] += split_result["total_images"]
    
    return result


def inspect_shelf_life_dataset():
    """
    Inspect the Banana Shelf Life Dataset (YOLO format).
    Works from actual files on disk rather than trusting YAML paths.
    Expected structure: train/images/, train/labels/, data.yaml
    """
    result = {
        "dataset": "Banana Shelf Life Dataset",
        "path": str(SHELF_LIFE_DIR),
        "splits": {},
        "total_images": 0,
        "data_yaml": None,
    }
    
    if not SHELF_LIFE_DIR.exists():
        result["error"] = "Directory not found"
        return result
    
    # Read data.yaml for reference
    data_yaml_path = SHELF_LIFE_DIR / "data.yaml"
    if data_yaml_path.exists():
        try:
            with open(data_yaml_path, "r") as f:
                result["data_yaml"] = yaml.safe_load(f)
        except Exception as exc:
            result["data_yaml_error"] = str(exc)
    
    # Known split directories to check (actual structure on disk)
    split_dirs = {
        "train": SHELF_LIFE_DIR / "train",
        "valid": SHELF_LIFE_DIR / "valid",
        "val": SHELF_LIFE_DIR / "val",
        "test": SHELF_LIFE_DIR / "test",
    }
    
    found_split = False
    
    for split_name, split_dir in split_dirs.items():
        if not split_dir.exists():
            continue
        
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        
        if not images_dir.exists() or not images_dir.is_dir():
            print(f"\n{split_name.upper()}: IMAGES DIRECTORY NOT FOUND at {images_dir}")
            split_result = {
                "configured_path": str(images_dir),
                "images_directory": str(images_dir),
                "labels_directory": str(labels_dir) if labels_dir.exists() else None,
                "images_directory_exists": False,
                "labels_directory_exists": labels_dir.exists() if labels_dir else False,
            }
            result["splits"][split_name] = split_result
            continue
        
        found_split = True
        
        images = get_image_files(images_dir)
        label_files = list(labels_dir.glob("*.txt")) if labels_dir.exists() else []
        
        # Check for missing labels
        missing_labels = []
        for img_path in images:
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                missing_labels.append(str(img_path.relative_to(PROJECT_ROOT)))
        
        # Parse label files for class distribution
        class_counter = Counter()
        invalid_labels = []
        
        for label_path in label_files:
            try:
                with open(label_path, "r") as f:
                    for line_number, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        try:
                            class_id = int(parts[0])
                        except ValueError:
                            invalid_labels.append({
                                "file": str(label_path),
                                "line": line_number,
                                "content": line,
                            })
                            continue
                        class_counter[class_id] += 1
            except Exception as exc:
                invalid_labels.append({
                    "file": str(label_path),
                    "error": str(exc),
                })
        
        print(f"  {split_name}: {len(images)} images, {len(label_files)} labels")
        print(f"  Class distribution: {dict(class_counter)}")
        print(f"  Invalid labels: {len(invalid_labels)}")
        
        # Summarize images
        def summarize_images(image_list):
            if not image_list:
                return {"count": 0}
            widths = []
            heights = []
            modes = []
            formats = []
            for img_path in image_list:
                info = inspect_image(img_path)
                if info.get("valid"):
                    widths.append(info["width"])
                    heights.append(info["height"])
                    modes.append(info["mode"])
                    formats.append(info["format"])
            return {
                "count": len(image_list),
                "width_range": (min(widths), max(widths)) if widths else None,
                "height_range": (min(heights), max(heights)) if heights else None,
                "modes": list(set(modes)),
                "formats": list(set(formats)),
            }
        
        # Save split information
        result["splits"][split_name] = {
            "images_directory": str(images_dir),
            "labels_directory": str(labels_dir) if labels_dir.exists() else None,
            "image_count": len(images),
            "label_count": len(label_files),
            "missing_label_count": len(missing_labels),
            "missing_label_examples": missing_labels[:100],
            "class_distribution": {
                str(class_id): count
                for class_id, count in sorted(class_counter.items())
            },
            "invalid_label_count": len(invalid_labels),
            "invalid_label_examples": invalid_labels[:100],
            "image_inspection": summarize_images(images),
        }
        
        result["total_images"] += len(images)
    
    if not found_split:
        print("\nERROR: No YOLO split directories were found.")
    
    return result


def inspect_timeseries_dataset():
    """
    Inspect the Banana Ripening Time Series Dataset.
    Expected structure: Image/Banana_ID_XXX/Day_X.jpg
    """
    result = {
        "dataset": "Banana Ripening Time Series Dataset",
        "path": str(TIMESERIES_DIR),
        "bananas": {},
        "total_images": 0,
        "total_bananas": 0,
    }
    
    image_dir = TIMESERIES_DIR / "Image"
    if not image_dir.exists():
        result["error"] = "Image directory not found"
        return result
    
    for banana_dir in sorted(image_dir.iterdir()):
        if not banana_dir.is_dir() or not banana_dir.name.startswith("Banana_ID_"):
            continue
        
        banana_id = banana_dir.name
        images = get_image_files(banana_dir)
        
        banana_info = {
            "path": str(banana_dir.relative_to(PROJECT_ROOT)),
            "days": {},
            "image_count": len(images),
        }
        
        for img_path in sorted(images, key=lambda p: p.stem):
            day_name = img_path.stem  # e.g., "Day_0"
            img_info = inspect_image(img_path)
            img_info["path"] = str(img_path.relative_to(PROJECT_ROOT))
            banana_info["days"][day_name] = img_info
        
        result["bananas"][banana_id] = banana_info
        result["total_images"] += len(images)
    
    result["total_bananas"] = len(result["bananas"])
    return result


# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    print("=" * 60)
    print("BANANA LIFE AI - DATASET INSPECTION")
    print("=" * 60)
    
    report = {
        "project_root": str(PROJECT_ROOT),
        "timestamp": str(Path(__file__).stat().st_mtime),
        "datasets": {},
    }
    
    # Inspect Ripeness Dataset
    print("\n[1/3] Inspecting Banana Ripeness Classification Dataset...")
    ripeness_result = inspect_ripeness_dataset()
    report["datasets"]["ripeness"] = ripeness_result
    print(f"  Total images: {ripeness_result.get('total_images', 0)}")
    print(f"  Classes: {list(ripeness_result.get('class_distribution', {}).keys())}")
    for split, info in ripeness_result.get("splits", {}).items():
        if "total_images" in info:
            print(f"  {split}: {info['total_images']} images")
    
    # Inspect Shelf Life Dataset
    print("\n[2/3] Inspecting Banana Shelf Life Dataset...")
    shelf_life_result = inspect_shelf_life_dataset()
    report["datasets"]["shelf_life"] = shelf_life_result
    print(f"  Total images: {shelf_life_result.get('total_images', 0)}")
    if shelf_life_result.get("data_yaml"):
        print(f"  Classes from data.yaml: {shelf_life_result['data_yaml'].get('names', 'N/A')}")
    
    # Inspect Time Series Dataset
    print("\n[3/3] Inspecting Banana Ripening Time Series Dataset...")
    timeseries_result = inspect_timeseries_dataset()
    report["datasets"]["timeseries"] = timeseries_result
    print(f"  Total bananas: {timeseries_result.get('total_bananas', 0)}")
    print(f"  Total images: {timeseries_result.get('total_images', 0)}")
    
    # Save report
    print(f"\nSaving report to: {REPORT_PATH}")
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)
    
    print("\n" + "=" * 60)
    print("INSPECTION COMPLETE")
    print("=" * 60)
    
    # Summary
    total_images = sum(
        ds.get("total_images", 0) 
        for ds in report["datasets"].values()
    )
    print(f"Total images across all datasets: {total_images}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()