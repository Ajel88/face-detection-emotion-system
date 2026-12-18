import cv2
import matplotlib.pyplot as plt
from detection import FaceDetector
from preprocessing import FacePreprocessor

def main():
    print("\n" + "="*60)
    print("FACE DETECTION SYSTEM - COMMAND LINE TEST")
    print("="*60)
    
    image_path = input("\nEnter image path: ").strip().strip('"')
    
    if not image_path:
        print("No path provided")
        return
    
    print("\n[1/3] Initializing components...")
    detector = FaceDetector()
    preprocessor = FacePreprocessor()
    
    print("[2/3] Applying preprocessing...")
    original, processed = preprocessor.full_pipeline(image_path, "temp_processed_test.jpg")
    
    if original is None:
        print("ERROR: Cannot load image")
        return
    
    print("[3/3] Detecting faces...")
    faces, img_rgb = detector.detect_faces("temp_processed_test.jpg")
    
    if faces:
        result_img, num_faces = detector.draw_boxes(img_rgb, faces)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(result_img)
        plt.title(f"Detected {num_faces} face(s)")
        plt.axis('off')
        plt.show()
        
        print(detector.get_metrics_table(faces))
        print(f"\n✅ Total faces detected: {num_faces}")
        
        confidences = [f['confidence'] for f in faces]
        print(f"📊 Average confidence: {sum(confidences)/len(confidences):.3f}")
    else:
        print("❌ No faces detected")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()