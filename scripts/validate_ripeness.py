from pathlib import Path
from PIL import Image
import hashlib

RIPENESS_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "Banana Ripeness Classification Dataset"

def check_image(image_path):
    """Check if image is valid and readable."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False

def get_image_hash(image_path):
    """Get MD5 hash of image file."""
    try:
        with open(image_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception:
        return None

def main():
    print("=" * 70)
    print("RIPENESS DATASET VALIDATION")
    print("=" * 70)
    
    if not RIPENESS_DIR.exists():
        print(f"ERROR: Directory not found: {RIPENESS_DIR}")
        return
    
    splits = ["train", "valid", "test"]
    total_images = 0
    corrupt_images = []
    duplicate_images = []
    seen_hashes = {}
    
    for split in splits:
        split_dir = RIPENESS_DIR / split
        if not split_dir.exists():
            print(f"\n{split.upper()}: Directory not found")
            continue
        
        print(f"\n{split.upper()} split:")
        split_images = 0
        
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            
            class_images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.png"))
            print(f"  {class_dir.name}: {len(class_images)} images")
            split_images += len(class_images)
            
            for image_path in class_images:
                total_images += 1
                
                # Check for corruption
                if not check_image(image_path):
                    corrupt_images.append(str(image_path.relative_to(RIPENESS_DIR)))
                    continue
                
                # Check for duplicates
                img_hash = get_image_hash(image_path)
                if img_hash:
                    if img_hash in seen_hashes:
                        duplicate_images.append({
                            "current": str(image_path.relative_to(RIPENESS_DIR)),
                            "previous": seen_hashes[img_hash]
                        })
                    else:
                        seen_hashes[img_hash] = str(image_path.relative_to(RIPENESS_DIR))
        
        print(f"  Total: {split_images} images")
    
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    print(f"Total images: {total_images}")
    print(f"Corrupt images: {len(corrupt_images)}")
    print(f"Duplicate images: {len(duplicate_images)}")
    if corrupt_images:
        print("\nCorrupt images:")
        for image in corrupt_images[:20]:
            print(f"  {image}")
    if duplicate_images:
        print("\nDuplicate examples:")
        for duplicate in duplicate_images[:20]:
            print(f"  {duplicate['current']}")
            print(f"  == {duplicate['previous']}")
    print("\n" + "=" * 70)
    if len(corrupt_images) == 0 and len(duplicate_images) == 0:
        print("✅ Ripeness dataset validation PASSED")
    else:
        print("⚠️ Ripeness dataset requires attention")

if __name__ == "__main__":
    main()