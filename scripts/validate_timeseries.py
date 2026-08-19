from pathlib import Path
from PIL import Image

TIMESERIES_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "banana_ripening_dataset_day0_to_day7" / "Image"

EXPECTED_DAYS = [f"Day_{i}.jpg" for i in range(8)]

def check_image(image_path):
    """Check if image is valid and readable."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False

def main():
    print("=" * 70)
    print("TIME-SERIES DATASET VALIDATION")
    print("=" * 70)
    
    if not TIMESERIES_DIR.exists():
        print(f"ERROR: Directory not found: {TIMESERIES_DIR}")
        return
    
    banana_dirs = sorted([d for d in TIMESERIES_DIR.iterdir() if d.is_dir()])
    
    complete_bananas = 0
    incomplete_bananas = 0
    corrupt_images = []
    
    for banana_dir in banana_dirs:
        print(f"\n{banana_dir.name}:")
        found_days = {}
        missing_days = []
        
        for day_file in EXPECTED_DAYS:
            image_path = banana_dir / day_file
            if image_path.exists():
                found_days[day_file] = image_path
            else:
                missing_days.append(day_file)
        
        extra_days = [f.name for f in banana_dir.iterdir() 
                      if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"} 
                      and f.name not in EXPECTED_DAYS]
        
        if missing_days:
            incomplete_bananas += 1
            print(f"  ❌ Missing days: {missing_days}")
        else:
            complete_bananas += 1
            print("  ✅ Day 0-7 complete")
        if extra_days:
            print(f"  ⚠️ Unexpected days: {extra_days}")
        for day, image_path in found_days.items():
            if not check_image(image_path):
                corrupt_images.append(str(image_path))
    
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    print(f"Total bananas: {len(banana_dirs)}")
    print(f"Complete bananas: {complete_bananas}")
    print(f"Incomplete bananas: {incomplete_bananas}")
    print(f"Corrupt images: {len(corrupt_images)}")
    if corrupt_images:
        print("\nCorrupt images:")
        for image in corrupt_images:
            print(f"  {image}")
    if incomplete_bananas == 0 and len(corrupt_images) == 0:
        print("\n✅ Time-series dataset is valid.")
    else:
        print("\n⚠️ Time-series dataset requires attention.")

if __name__ == "__main__":
    main()