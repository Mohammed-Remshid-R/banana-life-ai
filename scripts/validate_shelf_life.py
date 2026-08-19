from pathlib import Path
from collections import Counter

SHELF_LIFE_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "Banana Shelf life _150.v1i.yolov8"

def validate_yolo_labels(labels_dir, images_dir):
    """Validate YOLO label files and return statistics."""
    label_files = list(labels_dir.glob("*.txt"))
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.jpeg")) + list(images_dir.glob("*.png"))
    
    class_counter = Counter()
    invalid_labels = []
    missing_labels = []
    empty_labels = []
    
    image_stems = {f.stem for f in image_files}
    label_stems = {f.stem for f in label_files}
    
    # Check for missing labels
    for img_stem in image_stems:
        if img_stem not in label_stems:
            missing_labels.append(img_stem)
    
    # Parse label files
    for label_path in label_files:
        try:
            with open(label_path, "r") as f:
                lines = f.readlines()
            
            if not lines:
                empty_labels.append(label_path.name)
                continue
                
            for line_number, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    invalid_labels.append({
                        "file": label_path.name,
                        "line": line_number,
                        "content": line,
                        "error": "Expected 5 values (class x_center y_center width height)"
                    })
                    continue
                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Validate normalized coordinates (0-1)
                    if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= width <= 1 and 0 <= height <= 1):
                        invalid_labels.append({
                            "file": label_path.name,
                            "line": line_number,
                            "content": line,
                            "error": "Coordinates must be normalized (0-1)"
                        })
                        continue
                    
                    class_counter[class_id] += 1
                except ValueError:
                    invalid_labels.append({
                        "file": label_path.name,
                        "line": line_number,
                        "content": line,
                        "error": "Invalid number format"
                    })
        except Exception as exc:
            invalid_labels.append({
                "file": label_path.name,
                "error": str(exc)
            })
    
    return {
        "total_images": len(image_files),
        "total_labels": len(label_files),
        "class_distribution": dict(sorted(class_counter.items())),
        "missing_labels": missing_labels,
        "empty_labels": empty_labels,
        "invalid_labels": invalid_labels,
    }

def main():
    print("=" * 70)
    print("SHELF-LIFE YOLO DATASET VALIDATION")
    print("=" * 70)
    
    if not SHELF_LIFE_DIR.exists():
        print(f"ERROR: Directory not found: {SHELF_LIFE_DIR}")
        return
    
    # Check for split directories
    split_dirs = {
        "train": SHELF_LIFE_DIR / "train",
        "valid": SHELF_LIFE_DIR / "valid",
        "val": SHELF_LIFE_DIR / "val",
        "test": SHELF_LIFE_DIR / "test",
    }
    
    all_valid = True
    
    for split_name, split_dir in split_dirs.items():
        if not split_dir.exists():
            continue
            
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        
        if not images_dir.exists():
            print(f"\n{split_name.upper()}: Images directory not found at {images_dir}")
            all_valid = False
            continue
            
        print(f"\n{split_name.upper()} split:")
        print(f"  Images: {images_dir}")
        print(f"  Labels: {labels_dir}")
        
        results = validate_yolo_labels(labels_dir, images_dir)
        
        print(f"  Images: {results['total_images']}")
        print(f"  Labels: {results['total_labels']}")
        print(f"  Class distribution: {results['class_distribution']}")
        print(f"  Missing labels: {len(results['missing_labels'])}")
        print(f"  Empty labels: {len(results['empty_labels'])}")
        print(f"  Invalid labels: {len(results['invalid_labels'])}")
        
        if results['missing_labels']:
            print(f"  ❌ Missing labels (first 10): {results['missing_labels'][:10]}")
            all_valid = False
        if results['empty_labels']:
            print(f"  ⚠️ Empty labels (first 10): {results['empty_labels'][:10]}")
        if results['invalid_labels']:
            print(f"  ❌ Invalid labels (first 10): {results['invalid_labels'][:10]}")
            all_valid = False
        if not results['missing_labels'] and not results['empty_labels'] and not results['invalid_labels']:
            print("  ✅ All labels valid")
    
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    if all_valid:
        print("✅ Shelf-life YOLO dataset is valid.")
    else:
        print("⚠️ Shelf-life YOLO dataset requires attention.")

if __name__ == "__main__":
    main()