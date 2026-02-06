import cv2
import json
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
import time

from pose_estimator import PoseEstimator


class VideoProcessor:
    
    def __init__(self, estimator: PoseEstimator):
        self.estimator = estimator
        self.skeleton_edges = estimator.get_skeleton_edges()
    
    def process_video(
        self,
        input_path: str,
        output_path: str,
        json_path: str
    ):
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frames_data = []
        frame_index = 0
        
        total_inference_time = 0.0
        total_processing_time = 0.0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_start_time = time.time()
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            keypoints_raw, inference_time_ms = self.estimator.predict(frame_rgb)
            
            keypoints = self.estimator.postprocess_keypoints(
                keypoints_raw,
                height,
                width
            )
            
            pose_score = np.mean([kp['score'] for kp in keypoints])
            
            annotated_frame = self._annotate_frame(frame.copy(), keypoints)
            
            frame_time_ms = (time.time() - frame_start_time) * 1000
            self._draw_performance_text(annotated_frame, frame_time_ms, inference_time_ms)
            
            out.write(annotated_frame)
            
            timestamp_ms = int((frame_index / fps) * 1000) if fps > 0 else 0
            frames_data.append({
                "frame_index": frame_index,
                "timestamp_ms": timestamp_ms,
                "pose_score": float(pose_score),
                "keypoints": keypoints
            })
            
            total_inference_time += inference_time_ms
            total_processing_time += frame_time_ms
            
            frame_index += 1
            
            if frame_index % 30 == 0:
                avg_time = total_processing_time / frame_index
                print(f"Processed {frame_index}/{frame_count} (avg: {avg_time:.1f}ms/frame)")
        cap.release()
        out.release()
        
        self._save_json(json_path, fps, width, height, frame_index, frames_data)
    
    def _annotate_frame(
        self,
        frame: np.ndarray,
        keypoints: List[Dict[str, float]]
    ) -> np.ndarray:
        for edge in self.skeleton_edges:
            idx1, idx2 = edge
            kp1 = keypoints[idx1]
            kp2 = keypoints[idx2]
            
            if kp1['score'] > 0.3 and kp2['score'] > 0.3:
                pt1 = (int(kp1['x']), int(kp1['y']))
                pt2 = (int(kp2['x']), int(kp2['y']))
                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
        
        for kp in keypoints:
            if kp['score'] > 0.3:
                x, y = int(kp['x']), int(kp['y'])
                intensity = int(255 * kp['score'])
                cv2.circle(frame, (x, y), 5, (0, 0, intensity), -1)
                cv2.circle(frame, (x, y), 6, (255, 255, 255), 1)
        
        return frame
    
    def _draw_performance_text(
        self,
        frame: np.ndarray,
        frame_time_ms: float,
        inference_time_ms: float
    ):
        text_y = 30
        cv2.putText(
            frame,
            f"Frame: {frame_time_ms:.1f}ms (Inference: {inference_time_ms:.1f}ms)",
            (10, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
        cv2.putText(
            frame,
            f"Frame: {frame_time_ms:.1f}ms (Inference: {inference_time_ms:.1f}ms)",
            (10, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1
        )
    
    def _save_json(
        self,
        json_path: str,
        fps: float,
        width: int,
        height: int,
        frame_count: int,
        frames_data: List[Dict]
    ):
        output = {
            "meta": {
                "fps": float(fps),
                "width": width,
                "height": height,
                "frame_count": frame_count
            },
            "keypoint_format": self.estimator.get_keypoint_names(),
            "frames": frames_data
        }
        
        with open(json_path, 'w') as f:
            json.dump(output, f, indent=2)
        
        print("Saved keypoints JSON:", json_path)
