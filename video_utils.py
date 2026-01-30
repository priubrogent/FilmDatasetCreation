import cv2
import numpy as np


def extract_frame_with_offset(video_filename: str, frame_number: int, offset: int = 0) -> np.ndarray | None:
    """
    Extract a frame from a video at (frame_number + offset).

    Args:
        video_filename: Path to the video file
        frame_number: The base frame number to extract
        offset: Offset to add to the frame number (can be negative)

    Returns:
        The extracted frame as a numpy array, or None if extraction fails
    """
    target_frame = frame_number + offset

    if target_frame < 0:
        print(f"Error: Target frame {target_frame} is negative")
        return None

    cap = cv2.VideoCapture(video_filename)

    if not cap.isOpened():
        print(f"Error: Could not open video file {video_filename}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if target_frame >= total_frames:
        print(f"Error: Target frame {target_frame} exceeds total frames {total_frames}")
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print(f"Error: Could not read frame {target_frame}")
        return None

    return frame
