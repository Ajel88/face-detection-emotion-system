
import cv2
import numpy as np

def analyze_brightness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)
    return {
        'mean_brightness': mean_brightness,
        'is_dark': mean_brightness < 40,
        'is_bright': mean_brightness > 220
    }

def analyze_noise(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return {
        'laplacian_var': laplacian_var,
        'is_noisy': laplacian_var < 50
    }

def analyze_blur(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return {
        'laplacian_var': laplacian_var,
        'is_blurry': laplacian_var < 30
    }

def fix_darkness_gentle(image):
    gamma = 0.6
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    brightened = cv2.LUT(image, table)
    lab = cv2.cvtColor(brightened, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

def fix_noise_gentle(image):
    return cv2.bilateralFilter(image, d=5, sigmaColor=50, sigmaSpace=50)

def fix_blur_gentle(image):
    gaussian = cv2.GaussianBlur(image, (0, 0), 2)
    return cv2.addWeighted(image, 1.3, gaussian, -0.3, 0)

def fix_darkness_simple(image):
    """For extreme low-light images (DARK FACE)"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_eq = cv2.equalizeHist(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

def adaptive_preprocess(image):
    """
    Main preprocessing pipeline for Stage 2 integration.
    Input: BGR image (OpenCV format)
    Output: Enhanced BGR image
    """
    result = image.copy()
    actions = []
    
    brightness = analyze_brightness(image)
    noise = analyze_noise(image)
    blur = analyze_blur(image)
    
    fixes = []
    
    if brightness['is_dark']:
        fixes.append(('darkness', fix_darkness_gentle))
    if noise['is_noisy']:
        fixes.append(('noise', fix_noise_gentle))
    if blur['is_blurry']:
        fixes.append(('blur', fix_blur_gentle))
    
    for name, func in fixes[:2]:
        result = func(result)
        actions.append(name)
    
    return result, actions

# For DARK FACE extreme cases
def preprocess_darkface(image):
    """Specialized for extreme low-light"""
    return fix_darkness_simple(image)
