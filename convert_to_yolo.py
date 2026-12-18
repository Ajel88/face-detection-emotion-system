import os
import cv2
from pathlib import Path
from mtcnn import MTCNN

def auto_generate_yolo_labels(input_folder, output_folder):
    """
    Use MTCNN to detect faces and create YOLO labels
    """
    # Initialize MTCNN to detect faces
    detector = MTCNN()
    
    # YOLO folder structure
    yolo_images = Path(output_folder) / "images" / "train"
    yolo_labels = Path(output_folder) / "labels" / "train"
    
    yolo_images.mkdir(parents=True, exist_ok=True)
    yolo_labels.mkdir(parents=True, exist_ok=True)
    
    # Process images from friend's training folder
    images_folder = Path(input_folder) / "1_TRAINING_IMAGES"
    
    if not images_folder.exists():
        print(f"❌ Folder not found: {images_folder}")
        return
    
    image_files = list(images_folder.glob("*.jpg")) + list(images_folder.glob("*.png"))
    print(f"Found {len(image_files)} images to convert...")
    
    converted_count = 0
    error_count = 0
    
    for idx, img_file in enumerate(image_files):
        try:
            # Read image
            img = cv2.imread(str(img_file))
            if img is None:
                error_count += 1
                continue
            
            # Check minimum size
            h, w = img.shape[:2]
            if h < 50 or w < 50:
                error_count += 1
                continue
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Detect faces with MTCNN (with error handling)
            try:
                faces = detector.detect_faces(img_rgb)
            except Exception as e:
                error_count += 1
                continue
            
            # Create YOLO label file
            label_file = yolo_labels / f"{img_file.stem}.txt"
            
            with open(label_file, 'w') as f:
                for face in faces:
                    x, y, box_w, box_h = face['box']
                    
                    # Make sure coordinates are within image bounds
                    x = max(0, x)
                    y = max(0, y)
                    box_w = min(box_w, w - x)
                    box_h = min(box_h, h - y)
                    
                    if box_w <= 0 or box_h <= 0:
                        continue
                    
                    # Convert to YOLO format (center x, center y, width, height) normalized
                    center_x = (x + box_w/2) / w
                    center_y = (y + box_h/2) / h
                    width = box_w / w
                    height = box_h / h
                    
                    # Clamp values between 0 and 1
                    center_x = max(0, min(1, center_x))
                    center_y = max(0, min(1, center_y))
                    width = max(0, min(1, width))
                    height = max(0, min(1, height))
                    
                    # YOLO format: class_id center_x center_y width height
                    f.write(f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
            
            # Copy image to YOLO folder
            import shutil
            shutil.copy(img_file, yolo_images / img_file.name)
            converted_count += 1
            
            if (idx + 1) % 50 == 0:
                print(f"   Processed {idx + 1}/{len(image_files)} images...")
                
        except Exception as e:
            error_count += 1
            continue
    
    # Create data.yaml (only if we have converted images)
    if converted_count > 0:
        yaml_content = f"""path: {os.path.abspath(output_folder)}
train: images/train
val: images/train

nc: 1
names: ['face']
"""
        with open(Path(output_folder) / "data.yaml", "w") as f:
            f.write(yaml_content)
    
    print(f"\n✅ Conversion complete!")
    print(f"   Images converted: {converted_count}")
    print(f"   Errors encountered: {error_count}")
    print(f"   YOLO dataset saved to: {output_folder}")

if __name__ == "__main__":
    print("="*50)
    print("CONVERTING DATASET TO YOLO FORMAT")
    print("="*50)
    
    # Run the conversion
    auto_generate_yolo_labels(
        input_folder="STAGE1_COMPLETE_PACKAGE",
        output_folder="yolo_dataset"
    )
    
    print("\n" + "="*50)
    print("CONVERSION COMPLETE!")
    print("You can now use 'yolo_dataset' in Model Training tab")
    print("="*50)