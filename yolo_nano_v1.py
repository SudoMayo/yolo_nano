#!/usr/bin/env python3
"""
YOLO Nano Video Processor
Simple script to run YOLO object detection on a video and save the annotated output.
Works on Windows and macOS.

Usage:
    python yolo_nano_v1.py --input "path/to/video.mp4" --output "path/to/output.mp4"

Optional flags:
    --conf 0.5           : Detection confidence threshold (0.0-1.0, default 0.25)
    --pose              : Enable pose detection (requires mediapipe installed)
"""

import argparse
import time
from pathlib import Path
import cv2
from ultralytics import YOLO

# Try to import MediaPipe for pose detection (optional)
try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False


def draw_detection_box(frame, x1, y1, x2, y2, label, confidence):
    """Draw a bounding box with label and confidence on the frame."""
    color = (0, 255, 0)  # Green box
    thickness = 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Label and confidence text
    text = f"{label} {confidence:.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    text_thickness = 1
    
    # Get text size for background
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, text_thickness)
    
    # Draw background rectangle for text
    cv2.rectangle(frame, (x1, y1 - 25), (x1 + text_width + 5, y1), color, -1)
    
    # Draw text
    cv2.putText(frame, text, (x1 + 2, y1 - 7), font, font_scale, (0, 0, 0), text_thickness)


def draw_pose_landmarks(frame, landmarks, connections):
    """Draw pose keypoints and skeleton on the frame."""
    h, w = frame.shape[:2]
    
    # Draw keypoints
    for landmark in landmarks.landmark:
        if landmark.visibility < 0.3:  # Skip low-confidence keypoints
            continue
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
    
    # Draw connections (skeleton lines)
    for start_idx, end_idx in connections:
        start = landmarks.landmark[start_idx]
        end = landmarks.landmark[end_idx]
        
        if start.visibility < 0.3 or end.visibility < 0.3:
            continue
        
        x_start, y_start = int(start.x * w), int(start.y * h)
        x_end, y_end = int(end.x * w), int(end.y * h)
        cv2.line(frame, (x_start, y_start), (x_end, y_end), (255, 0, 0), 2)


def process_video(input_path, output_path, conf=0.25, enable_pose=False):
    """
    Main function to process video with YOLO detection.
    
    Args:
        input_path: Path to input video file or folder containing video
        output_path: Path to save output video (folder or file path)
        conf: Confidence threshold for detections (0.0-1.0)
        enable_pose: Enable pose detection if True
    """
    
    # Convert to Path objects
    p_in = Path(input_path).expanduser().resolve()
    p_out = Path(output_path).expanduser().resolve()
    
    # If input is a directory, find the first video file
    if p_in.is_dir():
        video_extensions = ['.mp4', '.mov', '.avi', '.mkv', '.flv', '.wmv']
        video_files = []
        for ext in video_extensions:
            video_files.extend(p_in.glob(f'*{ext}'))
            video_files.extend(p_in.glob(f'*{ext.upper()}'))
        
        if not video_files:
            raise FileNotFoundError(f"❌ No video files found in: {p_in}\nSupported formats: {', '.join(video_extensions)}")
        
        p_in = video_files[0]
        print(f"✓ Found video: {p_in.name}")
    
    # Check if input file exists
    if not p_in.exists():
        raise FileNotFoundError(f"❌ Input video not found: {p_in}")
    
    # Handle output path - if directory, create filename
    if p_out.is_dir():
        output_name = f"{p_in.stem}_detected.mp4"
        p_out = p_out / output_name
    elif p_out.suffix == '':
        p_out = p_out.with_suffix('.mp4')
    
    # Create output directory if needed
    p_out.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Input video:  {p_in}")
    print(f"Output video: {p_out}")
    print(f"Confidence:   {conf}")
    print(f"Pose detect:  {'Yes' if enable_pose else 'No'}")
    print(f"{'='*60}\n")
    
    # Load YOLO model
    print("Loading YOLO Nano model...")
    model = YOLO('yolov8n.pt')
    print("✓ Model loaded\n")
    
    # Initialize pose detector if requested
    pose_detector = None
    if enable_pose and HAS_MEDIAPIPE:
        print("Loading MediaPipe pose detector...")
        mp_pose = mp.solutions.pose
        pose_detector = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5
        )
        print("✓ Pose detector ready\n")
    elif enable_pose and not HAS_MEDIAPIPE:
        print("⚠ MediaPipe not installed. Skipping pose detection.\n")
    
    # Open input video
    cap = cv2.VideoCapture(str(p_in))
    if not cap.isOpened():
        raise RuntimeError(f"❌ Cannot open video: {p_in}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video info:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps:.1f}")
    print(f"  Total frames: {total_frames}\n")
    
    # Try to open video writer with different codecs
    fourcc_options = ['mp4v', 'MJPG', 'DIVX', 'XVID']
    writer = None
    used_codec = None
    
    for codec_name in fourcc_options:
        fourcc = cv2.VideoWriter_fourcc(*codec_name)
        writer = cv2.VideoWriter(str(p_out), fourcc, fps, (width, height))
        if writer.isOpened():
            used_codec = codec_name
            break
        writer.release()
    
    if writer is None or not writer.isOpened():
        raise RuntimeError(f"❌ Failed to open video writer. Try using .avi extension instead of .mp4")
    
    print(f"✓ Video writer ready (codec: {used_codec})\n")
    
    # Process video frames
    frame_count = 0
    start_time = time.time()
    
    try:
        print("Processing frames...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Run YOLO detection
            results = model(frame, conf=conf, verbose=False)
            
            # Draw detections
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        # Get box coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = model.names[class_id]
                        
                        # Draw box
                        draw_detection_box(frame, x1, y1, x2, y2, class_name, confidence)
            
            # Draw pose if enabled
            if pose_detector is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pose_results = pose_detector.process(frame_rgb)
                if pose_results.pose_landmarks:
                    draw_pose_landmarks(frame, pose_results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
            
            # Write frame to output
            writer.write(frame)
            
            # Print progress every 30 frames
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps_current = frame_count / elapsed
                print(f"  Processed {frame_count}/{total_frames} frames ({fps_current:.1f} FPS)", end='\r')
        
        print(f"  Processed {frame_count}/{total_frames} frames ✓                    ")
    
    finally:
        # Clean up
        cap.release()
        writer.release()
        if pose_detector:
            pose_detector.close()
    
    # Print final statistics
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"✓ Processing complete!")
    print(f"  Output saved: {p_out}")
    print(f"  File size: {p_out.stat().st_size / (1024**2):.1f} MB")
    print(f"  Time taken: {total_time:.1f}s")
    print(f"  Average speed: {total_frames/total_time:.1f} FPS")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run YOLO Nano object detection on a video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python yolo_nano_v1.py --input "video.mp4" --output "output.mp4"
  python yolo_nano_v1.py --input "/path/to/folder" --output "/path/to/folder" --conf 0.5
  python yolo_nano_v1.py --input "video.mp4" --output "output.mp4" --pose
        """
    )
    
    parser.add_argument("--input", required=True, help="Input video file or folder containing video")
    parser.add_argument("--output", required=True, help="Output folder or file path for processed video")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold (0.0-1.0)")
    parser.add_argument("--pose", action="store_true", help="Enable pose detection (requires mediapipe)")
    
    args = parser.parse_args()
    
    try:
        process_video(args.input, args.output, conf=args.conf, enable_pose=args.pose)
    except Exception as e:
        print(f"\n❌ Error: {e}\n")
        exit(1)

