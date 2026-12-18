import cv2
import numpy as np
from deepface import DeepFace

class EmotionAnalyzer:
    def __init__(self):
        self.emotion_colors = {
            'happy': (0, 255, 0),
            'sad': (255, 0, 0),
            'angry': (0, 0, 255),
            'surprise': (255, 255, 0),
            'fear': (255, 0, 255),
            'disgust': (0, 255, 255),
            'neutral': (128, 128, 128)
        }
    
    def analyze_face(self, face_roi):
        try:
            result = DeepFace.analyze(face_roi, actions=['emotion'], 
                                     enforce_detection=False, silent=True)
            return result[0]['dominant_emotion'], result[0]['emotion']
        except:
            return 'neutral', {'neutral': 0.8}
    
    def analyze_all_faces(self, img_rgb, faces):
        results = []
        for i, face in enumerate(faces):
            x, y, w, h = face['box']
            x, y = max(0, x), max(0, y)
            h_img, w_img = img_rgb.shape[:2]
            x_end, y_end = min(x + w, w_img), min(y + h, h_img)
            
            face_roi = img_rgb[y:y_end, x:x_end]
            
            if face_roi.size > 0:
                emotion, scores = self.analyze_face(face_roi)
                results.append({
                    'face_id': i + 1,
                    'emotion': emotion,
                    'confidence': max(scores.values()),
                    'all_scores': scores,
                    'box': (x, y, w, h)
                })
            else:
                results.append({
                    'face_id': i + 1,
                    'emotion': 'unknown',
                    'confidence': 0,
                    'all_scores': {},
                    'box': (x, y, w, h)
                })
        return results
    
    def draw_results(self, img_rgb, faces, emotion_results):
        result = img_rgb.copy()
        
        for i, face in enumerate(faces):
            x, y, w, h = face['box']
            x, y = max(0, x), max(0, y)
            
            emotion = emotion_results[i]['emotion'] if i < len(emotion_results) else 'neutral'
            color = self.emotion_colors.get(emotion, (255, 255, 255))
            
            cv2.rectangle(result, (x, y), (x+w, y+h), color, 3)
            
            label = f"{emotion.upper()}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(result, (x, y-25), (x+label_w+10, y), color, -1)
            cv2.putText(result, label, (x+5, y-8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            conf = face['confidence']
            cv2.putText(result, f"{conf:.2f}", (x, y+h+20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            if 'keypoints' in face:
                for (px, py) in face['keypoints'].values():
                    cv2.circle(result, (px, py), 3, (255, 255, 0), -1)
        
        return result
    
    def generate_report(self, emotion_results):
        if not emotion_results:
            return "No faces detected for emotion analysis"
        
        valid_results = [r for r in emotion_results if r['emotion'] != 'unknown']
        if not valid_results:
            return "Could not analyze emotions"
        
        from collections import Counter
        emotions = [r['emotion'] for r in valid_results]
        counts = Counter(emotions)
        dominant = counts.most_common(1)[0]
        
        sentiment_map = {'happy': 'Positive', 'surprise': 'Positive', 
                        'neutral': 'Neutral', 'sad': 'Negative',
                        'angry': 'Negative', 'fear': 'Negative', 'disgust': 'Negative'}
        
        overall_sentiment = sentiment_map.get(dominant[0], 'Neutral')
        
        report = f"""
EMOTION ANALYSIS REPORT
{'='*50}
Total Faces Analyzed: {len(valid_results)}
Dominant Emotion: {dominant[0].upper()} ({dominant[1]} faces)
Overall Sentiment: {overall_sentiment}

Emotion Distribution:
"""
        for emotion, count in counts.most_common():
            percentage = (count / len(valid_results)) * 100
            report += f"  {emotion:12} : {count} face(s) ({percentage:.1f}%)\n"
        
        report += f"\n{'='*50}\n"
        report += "Per-Face Analysis:\n"
        for r in valid_results:
            report += f"  Face {r['face_id']}: {r['emotion'].upper()} (confidence: {r['confidence']:.2f})\n"
        
        return report