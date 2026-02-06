import numpy as np
import tensorflow as tf
from typing import List, Tuple, Dict, Optional
import time


COCO_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

MOVENET_KEYPOINT_ORDER = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
]

SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
    (13, 15), (12, 14), (14, 16),
]


class PoseEstimator:
    
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.input_size = 192
        self._load_model(model_path)
    
    def _load_model(self, model_path: Optional[str] = None):
        if model_path:
            self.model = tf.saved_model.load(model_path)
        else:
            import tensorflow_hub as hub
            model_url = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
            try:
                print("Loading MoveNet Lightning model from TensorFlow Hub...")
                self.model = hub.load(model_url)
                print("Model loaded sucessfully!")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load MoveNet model from TensorFlow Hub.\n"
                    f"Error: {e}\n"
                    f"Please ensure tensorflow-hub is installed: pip install tensorflow-hub\n"
                    f"Or download the model manually and provide --model_path"
                )
    
    def preprocess(self, image: np.ndarray) -> tf.Tensor:
        image_tensor = tf.image.resize_with_pad(
            image,
            self.input_size,
            self.input_size
        )
        image_tensor = tf.cast(image_tensor, tf.int32)
        image_tensor = tf.expand_dims(image_tensor, axis=0)
        return image_tensor
    
    def predict(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        start_time = time.time()
        
        input_tensor = self.preprocess(image)
        outputs = self.model.signatures['serving_default'](input=input_tensor)
        keypoints = outputs['output_0'].numpy()[0, 0]
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        return keypoints, inference_time_ms
    
    def postprocess_keypoints(
        self,
        keypoints: np.ndarray,
        original_height: int,
        original_width: int
    ) -> List[Dict[str, float]]:
        result = []
        
        for i, name in enumerate(COCO_KEYPOINT_NAMES):
            y_norm, x_norm, confidence = keypoints[i]
            
            x = x_norm * original_width
            y = y_norm * original_height
            
            result.append({
                "name": name,
                "x": float(x),
                "y": float(y),
                "score": float(confidence)
            })
        
        return result
    
    def get_keypoint_names(self) -> List[str]:
        return COCO_KEYPOINT_NAMES.copy()
    
    def get_skeleton_edges(self) -> List[Tuple[int, int]]:
        return SKELETON_EDGES.copy()
