import cv2
import numpy as np
from pathlib import Path

class FacePreprocessor:
    def __init__(self):
        self.dataset_name = "WIDER Face"
        
    def histogram_equalization(self, image):
        if len(image.shape) == 3:
            yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
            yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        else:
            return cv2.equalizeHist(image)
    
    def denoise(self, image):
        return cv2.GaussianBlur(image, (5, 5), 0)
    
    def gamma_correction(self, image, gamma=1.2):
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
        return cv2.LUT(image, table)
    
    def full_pipeline(self, image_path, save_path=None):
        img = cv2.imread(image_path)
        if img is None:
            return None, None
        
        original = img.copy()
        img = self.histogram_equalization(img)
        img = self.denoise(img)
        img = self.gamma_correction(img)
        
        if save_path:
            cv2.imwrite(save_path, img)
        
        return original, img
    
    def batch_process(self, input_dir, output_dir):
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        processed_count = 0
        for ext in ['*.jpg', '*.png', '*.jpeg']:
            for img_file in input_path.glob(ext):
                save_path = output_path / img_file.name
                _, processed = self.full_pipeline(str(img_file), str(save_path))
                if processed is not None:
                    processed_count += 1
        
        return processed_count