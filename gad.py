import cv2
import torch
import time
import os
import numpy as np
from ultralytics import YOLO
from collections import deque, Counter
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import distance

# Initialize MediaPipe Face Mesh for facial landmarks
import mediapipe as mp
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=10,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# Load YOLOv8 Models
yolo_face_model_path = "C:/Users/admin/Documents/again_mini/yolov8n-face.pt"
yolo_general_model_path = "C:/Users/admin/Documents/again_mini/yolov8n.pt"

if not os.path.isfile(yolo_face_model_path):
    raise FileNotFoundError(f"YOLOv8 face model not found at {yolo_face_model_path}")
if not os.path.isfile(yolo_general_model_path):
    raise FileNotFoundError(f"YOLOv8 general model not found at {yolo_general_model_path}")

face_model = YOLO(yolo_face_model_path)
general_model = YOLO(yolo_general_model_path)

# File paths for Age and Gender Models
base_path = "C:/Users/admin/Documents/again_mini/"
ageProto = os.path.join(base_path, "age_deploy.prototxt")
ageModel = os.path.join(base_path, "age_net.caffemodel")
genderProto = os.path.join(base_path, "gender_deploy.prototxt")
genderModel = os.path.join(base_path, "gender_net.caffemodel")

# Check if files exist
for file in [ageProto, ageModel, genderProto, genderModel]:
    if not os.path.isfile(file):
        raise FileNotFoundError(f"File not found: {file}")

# Landmark indices for facial features (MediaPipe 468-point model)
LANDMARK_INDICES = {
    'jaw': [i for i in range(0, 17)],
    'right_eyebrow': [i for i in range(17, 22)],
    'left_eyebrow': [i for i in range(22, 27)],
    'nose_bridge': [i for i in range(27, 31)],
    'nose_tip': [i for i in range(31, 36)],
    'right_eye': [i for i in range(36, 42)],
    'left_eye': [i for i in range(42, 48)],
    'outer_lips': [i for i in range(48, 60)],
    'inner_lips': [i for i in range(60, 68)]
}

# Advanced age estimation parameters - research-based
AGE_RANGES = [
    (0, 2, "Infant", 0.85, {"skin_smoothness": 0.95, "facial_proportions": [0.33, 0.4, 0.27], "feature_prominence": 0.2}),
    (3, 6, "Toddler", 0.82, {"skin_smoothness": 0.9, "facial_proportions": [0.31, 0.41, 0.28], "feature_prominence": 0.35}),
    (7, 12, "Child", 0.78, {"skin_smoothness": 0.85, "facial_proportions": [0.29, 0.42, 0.29], "feature_prominence": 0.5}),
    (13, 19, "Teen", 0.75, {"skin_smoothness": 0.75, "facial_proportions": [0.28, 0.43, 0.29], "feature_prominence": 0.7}),
    (20, 32, "Young Adult", 0.72, {"skin_smoothness": 0.7, "facial_proportions": [0.27, 0.44, 0.29], "feature_prominence": 0.85}),
    (33, 45, "Adult", 0.72, {"skin_smoothness": 0.6, "facial_proportions": [0.27, 0.44, 0.29], "feature_prominence": 0.9}),
    (46, 60, "Middle Age", 0.76, {"skin_smoothness": 0.5, "facial_proportions": [0.26, 0.45, 0.29], "feature_prominence": 0.95}),
    (61, 75, "Senior", 0.82, {"skin_smoothness": 0.4, "facial_proportions": [0.25, 0.46, 0.29], "feature_prominence": 1.0}),
    (76, 100, "Elderly", 0.85, {"skin_smoothness": 0.3, "facial_proportions": [0.24, 0.47, 0.29], "feature_prominence": 1.0})
]

# Advanced gender-specific facial markers (based on facial morphology research)
GENDER_FACIAL_MARKERS = {
    'Male': {
        'jaw_strength': 0.8,           # Stronger jaw is more typical for males
        'brow_prominence': 0.75,       # More prominent brow ridge
        'cheekbone_height': 0.4,       # Lower cheekbones relatively
        'face_width_ratio': 0.95,      # Wider face relative to height
        'nose_width': 0.7,             # Wider nose
        'lip_fullness': 0.4,           # Thinner lips
        'eye_size_ratio': 0.6,         # Relatively smaller eyes
        'forehead_slope': 0.75,        # More sloped forehead
        'skin_texture': 0.7            # Rougher skin texture
    },
    'Female': {
        'jaw_strength': 0.4,           # More gracile jaw
        'brow_prominence': 0.3,        # Less prominent brow ridge
        'cheekbone_height': 0.8,       # Higher cheekbones
        'face_width_ratio': 0.85,      # Narrower face relative to height
        'nose_width': 0.5,             # Narrower nose
        'lip_fullness': 0.8,           # Fuller lips
        'eye_size_ratio': 0.8,         # Relatively larger eyes
        'forehead_slope': 0.4,         # More vertical forehead
        'skin_texture': 0.4            # Smoother skin texture
    }
}

# Model configurations
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
genderList = ['Male', 'Female']

# Load networks
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

class AdvancedFaceTracker:
    def __init__(self, max_faces=10, prediction_history=30):
        self.faces = {}
        self.next_id = 0
        self.max_faces = max_faces
        self.max_unseen_frames = 30
        self.prediction_history = prediction_history
        self.confidence_weights = [0.6, 0.8, 0.9, 1.0, 1.0, 0.9, 0.8, 0.7, 0.6]
        
    def update(self, face_boxes, age_preds, gender_preds, confidence_scores, face_embeddings=None):
        current_faces = set()
        results = []
        
        for i, box in enumerate(face_boxes):
            x1, y1, x2, y2 = box
            center = ((x1+x2)//2, (y1+y2)//2)
            face_id = None
            min_dist = float('inf')
            face_size = max((x2-x1), (y2-y1))
            
            for f_id, face_data in self.faces.items():
                if face_data['unseen_frames'] > 0:
                    last_center = face_data['center']
                    dist = np.sqrt((center[0]-last_center[0])**2 + (center[1]-last_center[1])**2)
                    normalized_dist = dist / max(face_size, 1)
                    prev_movement = face_data.get('movement', 0)
                    adjusted_dist = normalized_dist / (1 + 0.5 * min(prev_movement, 1))
                    
                    if face_embeddings is not None and 'embedding' in face_data and i < len(face_embeddings):
                        embed_dist = distance.cosine(face_embeddings[i], face_data['embedding'])
                        adjusted_dist = 0.6 * adjusted_dist + 0.4 * embed_dist
                    
                    if adjusted_dist < min_dist and adjusted_dist < 0.3:
                        min_dist = adjusted_dist
                        face_id = f_id
            
            if face_id is None:
                face_id = self.next_id
                self.next_id += 1
                self.faces[face_id] = {
                    'center': center,
                    'unseen_frames': 0,
                    'age_history': deque(maxlen=self.prediction_history),
                    'gender_history': deque(maxlen=self.prediction_history),
                    'confidence_history': deque(maxlen=self.prediction_history),
                    'motion_history': deque(maxlen=10),
                    'last_positions': deque(maxlen=5)
                }
            
            old_center = self.faces[face_id].get('center', center)
            self.faces[face_id]['center'] = center
            self.faces[face_id]['unseen_frames'] = 0
            self.faces[face_id]['box'] = box
            
            movement = np.sqrt((center[0]-old_center[0])**2 + (center[1]-old_center[1])**2) / max(face_size, 1)
            self.faces[face_id]['movement'] = movement
            self.faces[face_id]['last_positions'].append(center)
            
            if face_embeddings is not None and i < len(face_embeddings):
                self.faces[face_id]['embedding'] = face_embeddings[i]
            
            if i < len(age_preds):
                self.faces[face_id]['age_history'].append(age_preds[i])
                self.faces[face_id]['gender_history'].append(gender_preds[i])
                self.faces[face_id]['confidence_history'].append(confidence_scores[i])
            
            if len(self.faces[face_id]['age_history']) > 0:
                weights = self.confidence_weights[-len(self.faces[face_id]['age_history']):]
                ages = list(self.faces[face_id]['age_history'])
                stable_age = int(self._weighted_median(ages, weights))
                
                gender_counts = Counter(self.faces[face_id]['gender_history'])
                if len(gender_counts) > 0:
                    gender_weights = {}
                    for j, (g, c) in enumerate(zip(self.faces[face_id]['gender_history'], 
                                                 self.faces[face_id]['confidence_history'])):
                        w = weights[j % len(weights)] * (c/100)
                        gender_weights[g] = gender_weights.get(g, 0) + w
                    
                    stable_gender = max(gender_weights, key=gender_weights.get)
                else:
                    stable_gender = 'Unknown'
                
                recent_confidence = list(self.faces[face_id]['confidence_history'])[-5:]
                avg_confidence = np.mean(recent_confidence) if recent_confidence else 0
                
                if len(self.faces[face_id]['age_history']) >= 5:
                    age_stability = 1 - (np.std(list(self.faces[face_id]['age_history'])[-5:]) / (stable_age + 1))
                    gender_stability = sum(1 for g in list(self.faces[face_id]['gender_history'])[-5:] 
                                          if g == stable_gender) / 5
                    
                    stability_factor = 0.7 * age_stability + 0.3 * gender_stability
                    avg_confidence *= (1 + 0.2 * stability_factor)
            else:
                stable_age = 0
                stable_gender = 'Unknown'
                avg_confidence = 0
            
            results.append((face_id, box, stable_age, stable_gender, avg_confidence))
            current_faces.add(face_id)
        
        for face_id in list(self.faces.keys()):
            if face_id not in current_faces:
                self.faces[face_id]['unseen_frames'] += 1
                if self.faces[face_id]['unseen_frames'] > self.max_unseen_frames:
                    del self.faces[face_id]
        
        return results
    
    def _weighted_median(self, data, weights):
        if not data:
            return 0
        if len(data) != len(weights):
            weights = [1] * len(data)
            
        sorted_data, sorted_weights = zip(*sorted(zip(data, weights)))
        cumulative_weight = 0
        total_weight = sum(sorted_weights)
        
        for i, weight in enumerate(sorted_weights):
            cumulative_weight += weight
            if cumulative_weight >= total_weight / 2:
                if cumulative_weight == total_weight / 2 and i + 1 < len(sorted_data):
                    return (sorted_data[i] + sorted_data[i + 1]) / 2
                else:
                    return sorted_data[i]
        
        return data[0]

face_tracker = AdvancedFaceTracker()

class EnsembleModel:
    def __init__(self):
        self.age_corrections = np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [2.0, 1.5, 1.0, 0.8, 0.5, 0.5, 1.0, 1.5, 2.0],
            [3.0, 2.5, 2.0, 1.5, 1.0, 1.0, 1.5, 2.5, 3.5],
            [5.0, 4.0, 3.0, 2.0, 1.5, 1.5, 2.5, 4.0, 5.5],
        ])
        
    def adjust_age_prediction(self, predicted_age, confidence, gender, ethnicity=None):
        age_range_idx = 0
        for i, (start, end, _, _, _) in enumerate(AGE_RANGES):
            if start <= predicted_age <= end:
                age_range_idx = i
                break
        
        if confidence > 90:
            conf_idx = 0
        elif confidence > 80:
            conf_idx = 1
        elif confidence > 70:
            conf_idx = 2
        else:
            conf_idx = 3
            
        correction = self.age_corrections[conf_idx, age_range_idx]
        
        if gender == 'Female':
            if predicted_age < 20:
                correction += 1.0
            elif predicted_age > 40:
                correction -= 1.0
        
        if ethnicity:
            if ethnicity == 'eastern_asian' and predicted_age > 35:
                correction -= 0.8
            elif ethnicity == 'african' and predicted_age < 30:
                correction += 1.2
        
        adjusted_age = predicted_age + correction
        adjusted_age = max(1, min(100, adjusted_age))
        
        return int(adjusted_age)
    
    def ensemble_gender_prediction(self, gender_pred, facial_features, age):
        gender_idx = gender_pred[0].argmax()
        gender = genderList[gender_idx]
        base_confidence = float(gender_pred[0].max()) * 100
        
        if age < 12:
            base_confidence *= 0.8
        
        if facial_features:
            male_score = sum(
                abs(facial_features.get(k, 0.5) - GENDER_FACIAL_MARKERS['Male'][k])
                for k in GENDER_FACIAL_MARKERS['Male']
            )
            female_score = sum(
                abs(facial_features.get(k, 0.5) - GENDER_FACIAL_MARKERS['Female'][k])
                for k in GENDER_FACIAL_MARKERS['Female']
            )
            
            if male_score < female_score:
                feature_gender = 'Male'
                feature_confidence = 100 * (1 - male_score/(male_score + female_score))
            else:
                feature_gender = 'Female'
                feature_confidence = 100 * (1 - female_score/(male_score + female_score))
            
            if gender == feature_gender:
                final_confidence = min(95, 0.6*base_confidence + 0.4*feature_confidence)
                final_gender = gender
            else:
                if base_confidence > feature_confidence + 10:
                    final_gender = gender
                    final_confidence = base_confidence * 0.8
                else:
                    final_gender = feature_gender
                    final_confidence = feature_confidence * 0.8
        else:
            final_gender = gender
            final_confidence = base_confidence
        
        return final_gender, final_confidence

ensemble_model = EnsembleModel()

def detect_ethnicity(face):
    if face.size == 0:
        return "caucasian"
    
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    avg_b = np.mean(b)
    
    if avg_b < 128:
        return "eastern_asian"
    elif avg_b < 140:
        return "caucasian"
    else:
        return "african"

def extract_facial_features(face_img, landmarks=None):
    if face_img.size == 0 or face_img.shape[0] < 60 or face_img.shape[1] < 60:
        return None
    
    try:
        height, width = face_img.shape[:2]
        features = {}
        
        if landmarks is not None:
            # Calculate facial features based on landmarks
            # Jaw strength (width to height ratio)
            jaw_left = landmarks[LANDMARK_INDICES['jaw'][0]]
            jaw_right = landmarks[LANDMARK_INDICES['jaw'][-1]]
            jaw_width = np.sqrt((jaw_right.x - jaw_left.x)**2 + (jaw_right.y - jaw_left.y)**2)
            chin = landmarks[LANDMARK_INDICES['jaw'][8]]
            forehead = landmarks[LANDMARK_INDICES['jaw'][0]]  # Approximation
            face_height = np.sqrt((chin.x - forehead.x)**2 + (chin.y - forehead.y)**2)
            features['jaw_strength'] = min(1.0, (jaw_width / face_height) * 0.6)
            
            # Brow prominence (average y-position of brows)
            left_brow = np.mean([landmarks[i].y for i in LANDMARK_INDICES['left_eyebrow']])
            right_brow = np.mean([landmarks[i].y for i in LANDMARK_INDICES['right_eyebrow']])
            brow_position = (left_brow + right_brow) / 2
            eye_position = np.mean([landmarks[i].y for i in LANDMARK_INDICES['left_eye'] + LANDMARK_INDICES['right_eye']])
            features['brow_prominence'] = max(0.1, min(1.0, (eye_position - brow_position) * 5))
            
            # Face width ratio
            features['face_width_ratio'] = jaw_width / face_height
            
            # Eye size ratio
            left_eye_width = np.sqrt(
                (landmarks[LANDMARK_INDICES['left_eye'][3]].x - landmarks[LANDMARK_INDICES['left_eye'][0]].x)**2 +
                (landmarks[LANDMARK_INDICES['left_eye'][3]].y - landmarks[LANDMARK_INDICES['left_eye'][0]].y)**2
            )
            right_eye_width = np.sqrt(
                (landmarks[LANDMARK_INDICES['right_eye'][3]].x - landmarks[LANDMARK_INDICES['right_eye'][0]].x)**2 +
                (landmarks[LANDMARK_INDICES['right_eye'][3]].y - landmarks[LANDMARK_INDICES['right_eye'][0]].y)**2
            )
            avg_eye_width = (left_eye_width + right_eye_width) / 2
            features['eye_size_ratio'] = min(1.0, avg_eye_width / jaw_width * 3)
            
            # Lip fullness (ratio of height to width)
            lip_top = landmarks[LANDMARK_INDICES['outer_lips'][12]]
            lip_bottom = landmarks[LANDMARK_INDICES['outer_lips'][16]]
            lip_left = landmarks[LANDMARK_INDICES['outer_lips'][0]]
            lip_right = landmarks[LANDMARK_INDICES['outer_lips'][6]]
            lip_height = np.sqrt((lip_bottom.x - lip_top.x)**2 + (lip_bottom.y - lip_top.y)**2)
            lip_width = np.sqrt((lip_right.x - lip_left.x)**2 + (lip_right.y - lip_left.y)**2)
            features['lip_fullness'] = min(1.0, lip_height / lip_width * 2)
            
            # Forehead slope (angle between forehead points)
            forehead_left = landmarks[LANDMARK_INDICES['jaw'][0]]
            forehead_right = landmarks[LANDMARK_INDICES['jaw'][16]]
            forehead_center = landmarks[LANDMARK_INDICES['nose_bridge'][0]]
            vec1 = (forehead_center.x - forehead_left.x, forehead_center.y - forehead_left.y)
            vec2 = (forehead_center.x - forehead_right.x, forehead_center.y - forehead_right.y)
            angle = np.arccos(vec1[0]*vec2[0] + vec1[1]*vec2[1]) / (
                np.sqrt(vec1[0]**2 + vec1[1]**2) * np.sqrt(vec2[0]**2 + vec2[1]**2))
            features['forehead_slope'] = min(1.0, max(0.1, angle / np.pi))
            
            # Cheekbone height (relative position)
            left_cheek = landmarks[LANDMARK_INDICES['left_eye'][0]]
            right_cheek = landmarks[LANDMARK_INDICES['right_eye'][0]]
            nose_tip = landmarks[LANDMARK_INDICES['nose_tip'][2]]
            cheek_height = ((left_cheek.y + right_cheek.y)/2 - nose_tip.y) / face_height
            features['cheekbone_height'] = min(1.0, max(0.1, cheek_height * 3))
            
            # Nose width
            nose_left = landmarks[LANDMARK_INDICES['nose_tip'][0]]
            nose_right = landmarks[LANDMARK_INDICES['nose_tip'][4]]
            nose_width = np.sqrt((nose_right.x - nose_left.x)**2 + (nose_right.y - nose_left.y)**2)
            features['nose_width'] = min(1.0, nose_width / jaw_width * 2)
            
            # Calculate symmetry
            left_points = np.array([(landmarks[i].x, landmarks[i].y) 
                                  for i in LANDMARK_INDICES['left_eyebrow'] + LANDMARK_INDICES['left_eye']])
            right_points = np.array([(1 - landmarks[i].x, landmarks[i].y) 
                                   for i in LANDMARK_INDICES['right_eyebrow'] + LANDMARK_INDICES['right_eye']])
            if len(left_points) == len(right_points):
                diff = np.mean(np.abs(left_points - right_points))
                features['symmetry'] = 1 - min(1.0, diff * 5)
            else:
                features['symmetry'] = 0.5
        else:
            # Fallback to basic measurements if no landmarks
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            features = {
                'jaw_strength': min(1.0, (width / height) * 0.5),
                'brow_prominence': 0.5,
                'face_width_ratio': width / height,
                'eye_size_ratio': 0.5,
                'lip_fullness': 0.5,
                'forehead_slope': 0.5,
                'cheekbone_height': 0.5,
                'nose_width': 0.5,
                'symmetry': 0.5
            }
        
        return features
    except Exception as e:
        print(f"Feature extraction error: {e}")
        return None

def calculate_skin_age_features(face):
    if face.size == 0:
        return None
        
    try:
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        texture_density = np.sum(edges) / (edges.shape[0] * edges.shape[1] * 255)
        
        lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        skin_evenness = 1 - (np.std(l_channel) / 128)
        
        features = {
            'texture_density': texture_density,
            'skin_evenness': skin_evenness,
            'estimated_age_factor': min(1.0, texture_density * 5)
        }
        
        return features
    except Exception as e:
        print(f"Skin feature error: {e}")
        return None

def detect_facial_landmarks(face_img):
    """Detect facial landmarks using MediaPipe"""
    if face_img.size == 0:
        return None
    
    try:
        # Convert BGR to RGB
        rgb_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_img)
        
        if results.multi_face_landmarks:
            # Get the first face's landmarks
            landmarks = results.multi_face_landmarks[0].landmark
            return landmarks
        return None
    except Exception as e:
        print(f"Landmark detection error: {e}")
        return None

def predict_age_with_advanced_features(age_preds, face_quality=1.0, facial_features=None, ethnicity=None):
    age_probs = age_preds[0]
    valid_indices = np.where(age_probs > 0.1)[0]
    quality_factor = min(1.0, max(0.3, face_quality))
    
    total_weight = 0
    weighted_age = 0
    
    for i in valid_indices:
        age_range = AGE_RANGES[i]
        prob = age_probs[i] * quality_factor
        mid_age = (age_range[0] + age_range[1]) / 2
        weighted_age += mid_age * prob
        total_weight += prob
    
    if total_weight > 0:
        initial_age = weighted_age / total_weight
    else:
        initial_age = 30
        
    if facial_features:
        if 'estimated_age_factor' in facial_features:
            skin_factor = facial_features['estimated_age_factor']
            if skin_factor > 0.7:
                initial_age = min(initial_age * (1 + (skin_factor-0.7)*0.5), 100)
            elif skin_factor < 0.3:
                initial_age = max(initial_age * (1 - (0.3-skin_factor)*0.3), 1)
    
    if ethnicity:
        if ethnicity == 'eastern_asian' and initial_age > 40:
            initial_age *= 0.95
        elif ethnicity == 'caucasian' and initial_age > 50:
            initial_age *= 1.05
    
    final_age = max(1, min(100, initial_age))
    confidence = min(98.0, np.max(age_probs) * 100 * quality_factor)
    
    return int(final_age), confidence

def estimate_face_quality(face, detection_confidence):
    if face is None or face.size == 0:
        return 0.5
        
    try:
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        blur_value = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_factor = min(1.0, blur_value / 500)
        
        height, width = face.shape[:2]
        size = min(height, width)
        size_factor = min(1.0, size / 150)
        
        brightness = np.mean(gray) / 255
        lighting_factor = 1.0 - 2.0 * abs(0.5 - brightness)
        
        position_factor = min(1.0, detection_confidence / 0.9)
        
        quality = (0.3 * blur_factor + 
                  0.25 * size_factor + 
                  0.2 * lighting_factor + 
                  0.25 * position_factor)
        
        return 0.5 + 0.5 * quality
    except Exception as e:
        print(f"Quality estimation error: {e}")
        return 0.5

def highlight_faces(img, faces_data, show_age_gender=True, show_ids=True):
    img_copy = img.copy()
    font_scale = max(0.5, min(1.0, img.shape[1] / 1000))
    confidence_color_map = {
        90: (0, 255, 0),
        80: (0, 255, 255),
        70: (0, 255, 255),
        60: (0, 165, 255),
        0: (0, 0, 255)
    }
    
    for face_id, face_box, age, gender, confidence in faces_data:
        x1, y1, x2, y2 = face_box
        
        color_key = 0
        for thresh in sorted(confidence_color_map.keys(), reverse=True):
            if confidence >= thresh:
                color_key = thresh
                break
        color = confidence_color_map[color_key]
        
        face_size = max(x2-x1, y2-y1)
        thickness = max(1, min(3, face_size // 100))
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, thickness)
        
        if show_age_gender or show_ids:
            label_parts = []
            if show_ids:
                label_parts.append(f"ID:{face_id}")
            if show_age_gender:
                age_gender_text = f"{gender}, {age} years"
                label_parts.append(age_gender_text)
                if confidence:
                    label_parts.append(f"{confidence:.1f}%")
            
            label = " | ".join(label_parts)
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
            cv2.rectangle(img_copy, 
                          (x1, y1 - text_size[1] - 10), 
                          (x1 + text_size[0] + 10, y1), 
                          (0, 0, 0), -1)
            cv2.putText(img_copy, label, (x1 + 5, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    
    return img_copy

def get_face_analysis(frame, update_tracker=True, display_analysis=True):
    global face_tracker
    
    height, width = frame.shape[:2]
    min_size = min(height, width)
    
    face_results = face_model.predict(frame, conf=0.5, verbose=False)[0]
    face_boxes = []
    
    for result in face_results.boxes:
        x1, y1, x2, y2 = map(int, result.xyxy[0])
        conf = float(result.conf[0])
        face_size = min(x2-x1, y2-y1)
        if face_size < min_size * 0.05 or conf < 0.5:
            continue
        face_boxes.append((x1, y1, x2, y2))
    
    faces_data = []
    age_preds = []
    gender_preds = []
    confidence_scores = []
    
    for box in face_boxes:
        x1, y1, x2, y2 = box
        face_img = frame[y1:y2, x1:x2].copy()
        
        face_quality = estimate_face_quality(face_img, 0.85)
        
        if face_img.size == 0 or face_img.shape[0] < 10 or face_img.shape[1] < 10:
            continue
            
        # Detect facial landmarks
        landmarks = detect_facial_landmarks(face_img)
        
        # Extract facial features using landmarks
        facial_features = extract_facial_features(face_img, landmarks)
        skin_features = calculate_skin_age_features(face_img)
        if facial_features and skin_features:
            facial_features.update(skin_features)
        
        ethnicity = detect_ethnicity(face_img)
        
        try:
            face_blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
            
            # Gender prediction
            genderNet.setInput(face_blob)
            gender_pred = genderNet.forward()
            
            if facial_features:
                gender, gender_confidence = ensemble_model.ensemble_gender_prediction(gender_pred, facial_features, 0)
            else:
                gender_idx = gender_pred[0].argmax()
                gender = genderList[gender_idx]
                gender_confidence = float(gender_pred[0][gender_idx]) * 100
            
            # Age prediction
            ageNet.setInput(face_blob)
            age_pred = ageNet.forward()
            
            age, age_confidence = predict_age_with_advanced_features(age_pred, face_quality, facial_features, ethnicity)
            final_age = ensemble_model.adjust_age_prediction(age, age_confidence, gender, ethnicity)
            
            overall_confidence = 0.6 * age_confidence + 0.4 * gender_confidence
            
            age_preds.append(final_age)
            gender_preds.append(gender)
            confidence_scores.append(overall_confidence)
            
        except Exception as e:
            print(f"Face processing error: {e}")
            age_preds.append(0)
            gender_preds.append("Unknown")
            confidence_scores.append(0)
    
    if update_tracker:
        faces_data = face_tracker.update(face_boxes, age_preds, gender_preds, confidence_scores)
    else:
        faces_data = []
        for i, box in enumerate(face_boxes):
            try:
                faces_data.append((i, box, age_preds[i], gender_preds[i], confidence_scores[i]))
            except IndexError:
                pass
    
    analyzed_frame = frame
    if display_analysis:
        analyzed_frame = highlight_faces(frame, faces_data)
    
    return analyzed_frame, faces_data, (age_preds, gender_preds, confidence_scores)

def analyze_batch_demographics(ages, genders, confidences, min_confidence=60):
    valid_indices = [i for i, conf in enumerate(confidences) if conf >= min_confidence]
    
    if not valid_indices:
        return {
            "status": "insufficient_data",
            "message": "No faces detected with sufficient confidence"
        }
    
    valid_ages = [ages[i] for i in valid_indices]
    valid_genders = [genders[i] for i in valid_indices]
    
    # Gender distribution
    gender_counts = Counter(valid_genders)
    gender_percentage = {g: round(count / len(valid_genders) * 100, 1) 
                         for g, count in gender_counts.items()}
    
    # Age distribution
    age_brackets = [
        (0, 12, "Child"),
        (13, 19, "Teen"),
        (20, 29, "Young Adult"),
        (30, 45, "Adult"),
        (46, 65, "Middle Age"),
        (66, 100, "Senior")
    ]
    
    bracket_counts = {label: 0 for _, _, label in age_brackets}
    for age in valid_ages:
        for min_age, max_age, label in age_brackets:
            if min_age <= age <= max_age:
                bracket_counts[label] += 1
                break
    
    age_percentage = {bracket: round(count / len(valid_ages) * 100, 1) 
                      for bracket, count in bracket_counts.items()}
    
    # Age statistics
    age_stats = {
        "mean": round(sum(valid_ages) / len(valid_ages), 1),
        "median": sorted(valid_ages)[len(valid_ages) // 2],
        "min": min(valid_ages),
        "max": max(valid_ages),
        "std_dev": round(np.std(valid_ages), 2)
    }
    
    # Combined demographics
    combined_stats = {}
    for gender in gender_counts:
        gender_ages = [ages[i] for i in valid_indices if genders[i] == gender]
        if gender_ages:
            combined_stats[gender] = {
                "count": len(gender_ages),
                "percentage": round(len(gender_ages) / len(valid_ages) * 100, 1),
                "mean_age": round(sum(gender_ages) / len(gender_ages), 1)
            }
    
    return {
        "status": "success",
        "total_valid_faces": len(valid_indices),
        "gender_distribution": gender_counts,
        "gender_percentage": gender_percentage,
        "age_distribution": bracket_counts,
        "age_percentage": age_percentage,
        "age_statistics": age_stats,
        "demographics_by_gender": combined_stats,
        "confidence_stats": {
            "mean": round(sum([confidences[i] for i in valid_indices]) / len(valid_indices), 1),
            "min": round(min([confidences[i] for i in valid_indices]), 1),
            "max": round(max([confidences[i] for i in valid_indices]), 1)
        }
    }

def display_demographic_analysis(img, analysis_results, position=(20, 40)):
    """Display demographic analysis results on frame"""
    if analysis_results.get("status") != "success":
        return img
        
    img_copy = img.copy()
    height, width = img_copy.shape[:2]
    font_scale = max(0.5, min(0.7, width / 1000))
    thickness = max(1, min(2, width // 800))
    line_height = int(25 * font_scale)
    
    # Background for text
    overlay = img_copy.copy()
    x, y = position
    panel_width = width // 4
    panel_height = 12 * line_height
    cv2.rectangle(overlay, (x-10, y-30), (x+panel_width, y+panel_height), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.7, img_copy, 0.3, 0, img_copy)
    
    # Title
    cv2.putText(img_copy, "Demographic Analysis", (x, y), 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale*1.2, (255,255,255), thickness, cv2.LINE_AA)
    y += line_height + 5
    
    # Total faces
    cv2.putText(img_copy, f"Detected Faces: {analysis_results['total_valid_faces']}", 
                (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness, cv2.LINE_AA)
    y += line_height
    
    # Gender distribution
    genders = analysis_results["gender_percentage"]
    gender_text = "Gender: " + ", ".join([f"{g}: {p}%" for g, p in genders.items()])
    cv2.putText(img_copy, gender_text, (x, y), 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness, cv2.LINE_AA)
    y += line_height
    
    # Age statistics
    age_stats = analysis_results["age_statistics"]
    cv2.putText(img_copy, f"Age: {age_stats['mean']}±{age_stats['std_dev']} yrs", 
                (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness, cv2.LINE_AA)
    y += line_height
    
    cv2.putText(img_copy, f"Age Range: {age_stats['min']}-{age_stats['max']} yrs", 
                (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness, cv2.LINE_AA)
    y += line_height
    
    # Age distribution
    y += 5
    cv2.putText(img_copy, "Age Distribution:", (x, y), 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness, cv2.LINE_AA)
    y += line_height
    
    for bracket, percentage in analysis_results["age_percentage"].items():
        if percentage > 0:
            cv2.putText(img_copy, f"  {bracket}: {percentage}%", 
                        (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness, cv2.LINE_AA)
            y += line_height
    
    # Draw a simple bar chart for gender distribution
    if len(genders) > 0:
        y += line_height // 2
        bar_height = line_height // 2
        max_bar_width = panel_width - 20
        
        y_bar = y
        for gender, percentage in genders.items():
            bar_width = int(max_bar_width * percentage / 100)
            
            if gender == "Male":
                color = (255, 0, 0)
            elif gender == "Female":
                color = (0, 255, 255)
            else:
                color = (180, 180, 180)
                
            cv2.rectangle(img_copy, (x, y_bar), (x + bar_width, y_bar + bar_height), color, -1)
            cv2.putText(img_copy, f"{gender}", (x + bar_width + 5, y_bar + bar_height), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.8, (255,255,255), 1, cv2.LINE_AA)
            y_bar += bar_height + 5
    
    return img_copy

def process_video_demographics(video_path, output_path=None, fps=None, frame_interval=5, confidence_threshold=60):
    """Process video and extract demographic statistics over time"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None
    
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fps = fps if fps else orig_fps
    out = None
    
    if output_path:
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))
    
    time_series_data = {
        "frame_numbers": [],
        "timestamps": [],
        "total_faces": [],
        "male_percentage": [],
        "female_percentage": [],
        "avg_age": [],
        "age_groups": {label: [] for _, _, label in [
            (0, 12, "Child"),
            (13, 19, "Teen"),
            (20, 29, "Young Adult"),
            (30, 45, "Adult"),
            (46, 65, "Middle Age"),
            (66, 100, "Senior")
        ]}
    }
    
    all_faces_ages = []
    all_faces_genders = []
    all_faces_confidences = []
    
    frame_idx = 0
    processed_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % frame_interval == 0:
                # Process this frame
                analyzed_frame, faces_data, (ages, genders, confidences) = get_face_analysis(frame)
                
                # Store data for overall analysis
                all_faces_ages.extend(ages)
                all_faces_genders.extend(genders)
                all_faces_confidences.extend(confidences)
                
                # Analyze demographics for this frame
                if faces_data:
                    frame_ages = [age for _, _, age, _, conf in faces_data if conf >= confidence_threshold]
                    frame_genders = [gender for _, _, _, gender, conf in faces_data if conf >= confidence_threshold]
                    frame_confidences = [conf for _, _, _, _, conf in faces_data if conf >= confidence_threshold]
                    
                    analysis = analyze_batch_demographics(frame_ages, frame_genders, frame_confidences, confidence_threshold)
                    
                    if analysis["status"] == "success":
                        timestamp = frame_idx / orig_fps
                        
                        time_series_data["frame_numbers"].append(frame_idx)
                        time_series_data["timestamps"].append(timestamp)
                        time_series_data["total_faces"].append(len(frame_ages))
                        
                        # Gender data
                        time_series_data["male_percentage"].append(
                            analysis["gender_percentage"].get("Male", 0))
                        time_series_data["female_percentage"].append(
                            analysis["gender_percentage"].get("Female", 0))
                        
                        # Age data
                        time_series_data["avg_age"].append(analysis["age_statistics"]["mean"])
                        
                        # Age groups
                        for group in time_series_data["age_groups"]:
                            time_series_data["age_groups"][group].append(
                                analysis["age_percentage"].get(group, 0))
                        
                        # Display analysis on frame
                        analyzed_frame = display_demographic_analysis(analyzed_frame, analysis)
                
                # Write frame to output video
                if out:
                    out.write(analyzed_frame)
                
                processed_count += 1
                
                # Display progress
                progress = (frame_idx + 1) / frame_count * 100
                print(f"\rProcessing: {progress:.1f}% complete", end="")
            
            frame_idx += 1
    
    except Exception as e:
        print(f"\nError during video processing: {e}")
    finally:
        cap.release()
        if out:
            out.write(analyzed_frame)
            out.release()
        print("\nVideo processing complete.")
    
    # Calculate overall statistics
    overall_analysis = analyze_batch_demographics(all_faces_ages, all_faces_genders, all_faces_confidences, confidence_threshold)
    
    # Time series smoothing for visualization
    if time_series_data["timestamps"]:
        for key in ["male_percentage", "female_percentage", "avg_age"]:
            if time_series_data[key]:
                time_series_data[key] = gaussian_filter1d(time_series_data[key], sigma=2).tolist()
        
        for group in time_series_data["age_groups"]:
            if time_series_data["age_groups"][group]:
                time_series_data["age_groups"][group] = gaussian_filter1d(
                    time_series_data["age_groups"][group], sigma=2).tolist()
    
    results = {
        "overall_analysis": overall_analysis,
        "time_series": time_series_data,
        "processed_frames": processed_count,
        "total_frames": frame_count,
        "fps": orig_fps,
        "duration": frame_count / orig_fps,
    }
    
    return results

def process_image_demographics(image_path, output_path=None):
    """Process a single image and extract demographic statistics"""
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Could not open image {image_path}")
        return None
    
    analyzed_image, faces_data, (ages, genders, confidences) = get_face_analysis(image)
    analysis = analyze_batch_demographics(ages, genders, confidences)
    
    if output_path and analysis["status"] == "success":
        result_image = display_demographic_analysis(analyzed_image, analysis)
        cv2.imwrite(output_path, result_image)
    
    return analysis, analyzed_image

def main():
    """Main function to run the program"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Advanced Face Demographics Analysis")
    parser.add_argument("--input", "-i", required=True, help="Path to input video or image")
    parser.add_argument("--output", "-o", help="Path to output video or image (optional)")
    parser.add_argument("--type", "-t", choices=["video", "image"], help="Input type (video or image)")
    parser.add_argument("--interval", "-n", type=int, default=5, help="Process every Nth frame (video only)")
    parser.add_argument("--confidence", "-c", type=float, default=60, help="Minimum confidence threshold (0-100)")
    parser.add_argument("--fps", type=float, help="Output video FPS (defaults to input FPS)")
    
    args = parser.parse_args()
    
    input_path = args.input
    output_path = args.output
    
    # Auto-detect input type if not specified
    if not args.type:
        if input_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv')):
            args.type = "video"
        elif input_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            args.type = "image"
        else:
            print("Could not determine input type. Please specify --type")
            return
    
    print(f"Processing {args.type}: {input_path}")
    
    if args.type == "video":
        results = process_video_demographics(
            input_path, output_path, args.fps, args.interval, args.confidence)
        
        if results:
            # Print summary statistics
            analysis = results["overall_analysis"]
            if analysis["status"] == "success":
                print("\nOverall Demographics Summary:")
                print(f"Total valid faces detected: {analysis['total_valid_faces']}")
                print("\nGender Distribution:")
                for gender, percentage in analysis['gender_percentage'].items():
                    print(f"  {gender}: {percentage}%")
                
                print("\nAge Statistics:")
                age_stats = analysis["age_statistics"]
                print(f"  Mean Age: {age_stats['mean']} years")
                print(f"  Age Range: {age_stats['min']} - {age_stats['max']} years")
                print(f"  Standard Deviation: {age_stats['std_dev']} years")
                
                print("\nAge Distribution:")
                for bracket, percentage in analysis["age_percentage"].items():
                    if percentage > 0:
                        print(f"  {bracket}: {percentage}%")
                        
                if output_path:
                    print(f"\nProcessed video saved to: {output_path}")
                
                # Save time series data
                if output_path:
                    json_path = output_path + ".json"
                    import json
                    with open(json_path, 'w') as f:
                        json.dump(results, f)
                    print(f"Analysis data saved to: {json_path}")
            else:
                print("\nNo valid faces detected in the video.")
    
    elif args.type == "image":
        analysis, analyzed_image = process_image_demographics(input_path, output_path)
        
        if analysis and analysis["status"] == "success":
            print("\nImage Demographics Summary:")
            print(f"Total faces detected: {analysis['total_valid_faces']}")
            
            print("\nGender Distribution:")
            for gender, percentage in analysis['gender_percentage'].items():
                print(f"  {gender}: {percentage}%")
            
            print("\nAge Statistics:")
            age_stats = analysis["age_statistics"]
            print(f"  Mean Age: {age_stats['mean']} years")
            print(f"  Age Range: {age_stats['min']} - {age_stats['max']} years")
            print(f"  Standard Deviation: {age_stats['std_dev']} years")
            
            print("\nAge Distribution:")
            for bracket, percentage in analysis["age_percentage"].items():
                if percentage > 0:
                    print(f"  {bracket}: {percentage}%")
                    
            if output_path:
                print(f"\nAnalyzed image saved to: {output_path}")
                
                # Save analysis data
                json_path = output_path + ".json"
                import json
                with open(json_path, 'w') as f:
                    json.dump(analysis, f)
                print(f"Analysis data saved to: {json_path}")
        else:
            print("\nNo valid faces detected in the image.")

if __name__ == "__main__":
    main()