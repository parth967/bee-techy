#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

from video_processor import VideoProcessor
from pose_estimator import PoseEstimator


def main():
    parser = argparse.ArgumentParser(
        description="Process video to extract pose keypoints and create annotated output"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input video file path"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output annotated video file path"
    )
    parser.add_argument(
        "--json",
        type=str,
        required=True,
        help="Output JSON file path for keypoints"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    json_path = Path(args.json)
    
    if not input_path.exists():
        print(f"Error: Input file '{input_path}' does not exist.", file=sys.stderr)
        sys.exit(1)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("Loading pose estimator...")
    estimator = PoseEstimator()
    print("Processing video:", input_path)
    processor = VideoProcessor(estimator)
    try:
        processor.process_video(
            input_path=str(input_path),
            output_path=str(output_path),
            json_path=str(json_path)
        )
        print("Sucess!")
        print("Annotated video:", output_path)
        print("Keypoints JSON:", json_path)
    except Exception as e:
        print(f"Error processing video: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
