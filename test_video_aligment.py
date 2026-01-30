import cv2
import numpy as np
import sys

def align_and_combine_videos(duration_seconds=60):
    """
    Aligns three Blu-ray videos based on their offsets relative to a master
    scan and combines them into a side-by-side video.

    Args:
        duration_seconds: Number of seconds to process (default: 60 for first minute)
    """
    video_files = ['../NewTriAlign/videos/EyesWideRestored1_SHORT.mkv', '../NewTriAlign/videos/EyesWideRestored2_SHORT.mkv', "../NewTriAlign/videos/EyesWideShutOpenMate_SHORT.mkv"]
    absolute_start_frames = [0, 0, 0]

    output_filename = 'aligned_blurays_comparison.mp4'
    earliest_start = min(absolute_start_frames)
    print(f"Earliest Blu-ray start time is at frame {earliest_start}.")
    frame_offsets = [start - earliest_start for start in absolute_start_frames]
    
    print("\nCalculated relative offsets (frames to skip):")
    for i, f in enumerate(video_files):
        print(f"  - {f}: {frame_offsets[i]} frames")
    caps = [cv2.VideoCapture(f) for f in video_files]

    for i, cap in enumerate(caps):
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_files[i]}", file=sys.stderr)
            sys.exit(1)

    fps = caps[0].get(cv2.CAP_PROP_FPS)
    max_frames = int(fps * duration_seconds)
    print(f"\nWill process {duration_seconds} seconds ({max_frames} frames at {fps:.2f} FPS)")

    video_dims = []
    for i, cap in enumerate(caps):
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_dims.append((width, height))
        print(f"Video {i+1} resolution: {width}x{height}")

    target_height = min(h for w, h in video_dims)
    print(f"\nUsing target height: {target_height}px")

    output_widths = [int(w * target_height / h) for w, h in video_dims]
    output_width = sum(output_widths)
    output_height = target_height

    print(f"Output video resolution: {output_width}x{output_height} at {fps:.2f} FPS")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_filename, fourcc, fps, (output_width, output_height))

    print("\nApplying frame offsets...")
    for i, cap in enumerate(caps):
        offset = frame_offsets[i]
        if offset > 0:
            for _ in range(offset):
                ret, _ = cap.read()
                if not ret:
                    print(f"Warning: Video {video_files[i]} ended before its offset of {offset} frames was reached.", file=sys.stderr)
                    break
            print(f"  - Skipped {offset} frames for {video_files[i]}")

    print("\nProcessing and combining frames...")
    frame_count = 0
    while True:
        frames = []
        rets = []

        for i, cap in enumerate(caps):
            ret, frame = cap.read()
            rets.append(ret)
            if ret:
                current_height = frame.shape[0]
                if current_height != target_height:
                    new_width = output_widths[i]
                    frame = cv2.resize(frame, (new_width, target_height))

                filename = video_files[i]
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.0
                font_thickness = 2
                text_color = (255, 255, 255)  # White
                bg_color = (0, 0, 0)  # Black background

                (text_width, text_height), baseline = cv2.getTextSize(filename, font, font_scale, font_thickness)

                text_x = (frame.shape[1] - text_width) // 2
                text_y = text_height + 10

                cv2.rectangle(frame,
                            (text_x - 5, text_y - text_height - 5),
                            (text_x + text_width + 5, text_y + baseline + 5),
                            bg_color, -1)

                cv2.putText(frame, filename, (text_x, text_y), font, font_scale, text_color, font_thickness)

                frames.append(frame)

        if not all(rets):
            print("\nOne of the video streams ended. Finalizing video.")
            break

        combined_frame = np.hstack(frames)

        # Write the combined frame to the output video
        out.write(combined_frame)

        frame_count += 1
        if frame_count % 100 == 0:
            sys.stdout.write(f"\r  ... Processed {frame_count} frames.")
            sys.stdout.flush()

        # Stop after reaching the specified duration
        if frame_count >= max_frames:
            print(f"\n\nReached specified duration of {duration_seconds} seconds. Stopping.")
            break

    # --- Release all resources ---
    print(f"\nFinished processing. Total frames written: {frame_count}")
    for cap in caps:
        cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\nSuccessfully created '{output_filename}'!")

if __name__ == '__main__':
    align_and_combine_videos()