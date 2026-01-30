import cv2
import numpy as np
from tqdm import tqdm
import sys
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def detect_scene_changes(path: str, max_frames: int = 1800, resize: tuple = (160, 90),
                         threshold: float = 30.0, max_scenes: int = 20,
                         frames_after_cut: int = 5, min_scene_duration: int = 10,
                         fade_window: int = 5, brightness_threshold: float = 20.0) -> tuple:
    """
    Detects scene changes (cuts) in a video using histogram difference with fade filtering.

    A scene change is detected when consecutive frames have significantly different
    visual content, measured by histogram comparison. This version filters out
    fades to/from black and gradual transitions to focus on hard cuts.

    Args:
        path (str): Path to the video file.
        max_frames (int): Maximum number of frames to process.
        resize (tuple): The (width, height) to resize frames to before processing.
        threshold (float): Threshold for scene change detection (higher = fewer cuts).
        max_scenes (int): Maximum number of scene changes to return.
        frames_after_cut (int): Number of frames after the cut to use as representative frame.
        min_scene_duration (int): Minimum frames between detected cuts (filters fade frames).
        fade_window (int): Window size to check for gradual transitions (fades).
        brightness_threshold (float): Mean brightness below this is considered black (0-255).

    Returns:
        tuple: A tuple containing:
            - scene_change_indices (np.ndarray): Indices of representative frames after cuts.
            - scene_change_images (list): List of representative frames (BGR format).
            - diff_scores (np.ndarray): Difference scores between consecutive frames.
            - frame_indices (np.ndarray): Indices of all processed frames.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Error: Could not open video file at '{path}'")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_process = min(total_frames, max_frames)

    prev_hist = None
    diff_scores = []
    brightness_scores = []
    all_frames = []
    frame_indices = []

    # Process frames and compute differences
    with tqdm(total=frames_to_process, desc=f"Detecting scene changes in '{path}'") as pbar:
        frame_idx = 0
        while len(all_frames) < frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_resized = cv2.resize(gray, resize, interpolation=cv2.INTER_AREA)

            # Calculate histogram
            hist = cv2.calcHist([gray_resized], [0], None, [64], [0, 256]).flatten()
            hist /= (hist.sum() + 1e-8)

            # Calculate mean brightness
            brightness = gray_resized.mean()
            brightness_scores.append(brightness)

            # Compare with previous frame
            if prev_hist is not None:
                # Use histogram intersection distance
                diff = np.sum(np.abs(hist - prev_hist)) * 100
                diff_scores.append(diff)
            else:
                diff_scores.append(0.0)

            prev_hist = hist.copy()
            all_frames.append(frame.copy())
            frame_indices.append(frame_idx)
            frame_idx += 1
            pbar.update(1)

    cap.release()

    if not all_frames:
        raise ValueError(f"Error: No frames were read from '{path}'. The file might be empty or corrupted.")

    diff_scores = np.array(diff_scores)
    brightness_scores = np.array(brightness_scores)
    frame_indices = np.array(frame_indices)

    # Find peaks (scene changes) above threshold
    scene_change_mask = diff_scores > threshold
    potential_cuts = np.where(scene_change_mask)[0]

    if len(potential_cuts) == 0:
        print(f"  ⚠ No scene changes detected with threshold {threshold}. Using first frame.")
        scene_change_idx = np.array([frames_after_cut])
    else:
        # Filter out fades and false positives
        filtered_cuts = []

        for cut_idx in potential_cuts:
            # Skip if too close to previous cut (likely same fade/transition)
            if filtered_cuts and (cut_idx - filtered_cuts[-1]) < min_scene_duration:
                continue

            # Check if this is a fade to/from black
            is_fade = False

            # Check if current or nearby frames are black
            check_start = max(0, cut_idx - fade_window)
            check_end = min(len(brightness_scores), cut_idx + fade_window + 1)
            nearby_brightness = brightness_scores[check_start:check_end]

            # If any nearby frame is very dark, this might be a fade
            if np.any(nearby_brightness < brightness_threshold):
                is_fade = True

            # Check if the difference is gradual (fade) vs sudden (cut)
            # For a real cut, the difference should be sharp, not gradual
            if cut_idx >= fade_window and cut_idx < len(diff_scores) - fade_window:
                window_start = max(0, cut_idx - fade_window)
                window_end = min(len(diff_scores), cut_idx + fade_window + 1)
                window_diffs = diff_scores[window_start:window_end]

                # If multiple nearby frames also have high diff scores, it's a fade
                high_diff_count = np.sum(window_diffs > threshold * 0.6)
                if high_diff_count > fade_window:  # More than half the window
                    is_fade = True

            # Only keep if it's not a fade
            if not is_fade:
                filtered_cuts.append(cut_idx)

        scene_change_idx = np.array(filtered_cuts) if filtered_cuts else np.array([frames_after_cut])

        print(f"  Detected {len(potential_cuts)} raw peaks, filtered to {len(scene_change_idx)} hard cuts")

    # If too many scene changes, take the strongest ones
    if len(scene_change_idx) > max_scenes:
        # Get the indices of the top max_scenes strongest changes
        strongest_indices = np.argsort(diff_scores[scene_change_idx])[-max_scenes:]
        scene_change_idx = scene_change_idx[strongest_indices]
        scene_change_idx = np.sort(scene_change_idx)

    print(f"  Final: {len(scene_change_idx)} scene changes (threshold={threshold:.1f})")

    # Use frames AFTER the cut (not at the cut point) for better matching
    # This avoids black frames, fades, or transition frames
    representative_indices = []
    representative_images = []

    for cut_idx in scene_change_idx:
        # Use frame N frames after the cut
        repr_idx = min(cut_idx + frames_after_cut, len(all_frames) - 1)
        representative_indices.append(frame_indices[repr_idx])
        representative_images.append(all_frames[repr_idx])

    scene_change_indices = np.array(representative_indices)
    scene_change_images = representative_images

    return scene_change_indices, scene_change_images, diff_scores, frame_indices


def video_signatures(path: str, max_frames: int = 1800, resize: tuple = (160, 90)) -> np.ndarray:
    """
    Extracts per-frame signatures from a video file with enhanced features.

    Args:
        path (str): Path to the video file.
        max_frames (int): Maximum number of frames to process.
        resize (tuple): The (width, height) to resize frames to before processing.

    Returns:
        np.ndarray: A 2D array where each row is the signature of a frame.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Error: Could not open video file at '{path}'")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_process = min(total_frames, max_frames)

    sigs = []
    with tqdm(total=frames_to_process, desc=f"Processing '{path}'") as pbar:
        while len(sigs) < frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break

            # Resize frame
            frame_resized = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)

            # Convert to different color spaces for richer features
            gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2HSV)

            # Grayscale histogram
            hist_gray = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
            hist_gray /= (hist_gray.sum() + 1e-8)

            # Color histograms (HSV)
            hist_h = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
            hist_h /= (hist_h.sum() + 1e-8)

            hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
            hist_s /= (hist_s.sum() + 1e-8)

            # Spatial grid features (divide image into 2x2 grid)
            h, w = gray.shape
            h_half, w_half = h // 2, w // 2

            grid_means = [
                gray[:h_half, :w_half].mean(),
                gray[:h_half, w_half:].mean(),
                gray[h_half:, :w_half].mean(),
                gray[h_half:, w_half:].mean()
            ]

            # Edge density
            edges = cv2.Canny(gray, 50, 150)
            edge_density = edges.mean() / 255.0

            # Global statistics
            global_stats = [
                gray.mean(),
                gray.std(),
                edge_density
            ]

            # Combine all features
            sig = np.concatenate([
                hist_gray,      # 16 features
                hist_h,         # 8 features
                hist_s,         # 8 features
                grid_means,     # 4 features
                global_stats    # 3 features
            ])
            sigs.append(sig)
            pbar.update(1)

    cap.release()

    if not sigs:
        raise ValueError(f"Error: No frames were read from '{path}'. The file might be empty or corrupted.")

    return np.stack(sigs)


def visualize_scene_changes(scenes_a_idx, scenes_a_imgs, scenes_b_idx, scenes_b_imgs,
                           video_a_name, video_b_name, diff_a, diff_b,
                           output_path='scene_changes_debug.png'):
    """
    Visualizes the detected scene changes from both videos side by side,
    along with the difference plots.

    Args:
        scenes_a_idx: Frame indices for video A scene changes
        scenes_a_imgs: Frame images for video A scene changes
        scenes_b_idx: Frame indices for video B scene changes
        scenes_b_imgs: Frame images for video B scene changes
        video_a_name: Name of video A
        video_b_name: Name of video B
        diff_a: Difference scores for video A
        diff_b: Difference scores for video B
        output_path: Where to save the visualization
    """
    max_scenes = max(len(scenes_a_imgs), len(scenes_b_imgs))

    # Create figure with difference plots at top and scene images below
    fig = plt.figure(figsize=(18, 4 + 2.5 * max_scenes))
    gs = GridSpec(max_scenes + 1, 2, figure=fig, hspace=0.4, wspace=0.15,
                  height_ratios=[1.5] + [1] * max_scenes)

    fig.suptitle('Detected Scene Changes (Film Cuts)', fontsize=16, fontweight='bold', y=0.995)

    # Plot difference scores for video A
    ax_diff_a = fig.add_subplot(gs[0, 0])
    ax_diff_a.plot(diff_a, 'b-', linewidth=0.5, alpha=0.7)
    for idx in scenes_a_idx:
        if idx < len(diff_a):
            ax_diff_a.axvline(x=idx, color='r', alpha=0.6, linewidth=1.5)
            ax_diff_a.plot(idx, diff_a[idx], 'ro', markersize=6)
    ax_diff_a.set_title(f'{video_a_name} - Scene Change Detection', fontsize=11, fontweight='bold')
    ax_diff_a.set_xlabel('Frame Index', fontsize=9)
    ax_diff_a.set_ylabel('Difference Score', fontsize=9)
    ax_diff_a.grid(True, alpha=0.3)

    # Plot difference scores for video B
    ax_diff_b = fig.add_subplot(gs[0, 1])
    ax_diff_b.plot(diff_b, 'b-', linewidth=0.5, alpha=0.7)
    for idx in scenes_b_idx:
        if idx < len(diff_b):
            ax_diff_b.axvline(x=idx, color='r', alpha=0.6, linewidth=1.5)
            ax_diff_b.plot(idx, diff_b[idx], 'ro', markersize=6)
    ax_diff_b.set_title(f'{video_b_name} - Scene Change Detection', fontsize=11, fontweight='bold')
    ax_diff_b.set_xlabel('Frame Index', fontsize=9)
    ax_diff_b.set_ylabel('Difference Score', fontsize=9)
    ax_diff_b.grid(True, alpha=0.3)

    # Plot scene change frames from video A
    for i in range(max_scenes):
        ax = fig.add_subplot(gs[i + 1, 0])
        if i < len(scenes_a_imgs):
            img_rgb = cv2.cvtColor(scenes_a_imgs[i], cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_title(f'Cut #{i+1} - Frame {scenes_a_idx[i]}', fontsize=9)
        else:
            ax.text(0.5, 0.5, 'No scene change', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{video_a_name} - N/A', fontsize=9)
        ax.axis('off')

    # Plot scene change frames from video B
    for i in range(max_scenes):
        ax = fig.add_subplot(gs[i + 1, 1])
        if i < len(scenes_b_imgs):
            img_rgb = cv2.cvtColor(scenes_b_imgs[i], cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_title(f'Cut #{i+1} - Frame {scenes_b_idx[i]}', fontsize=9)
        else:
            ax.text(0.5, 0.5, 'No scene change', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{video_b_name} - N/A', fontsize=9)
        ax.axis('off')

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Scene change visualization saved to: {output_path}")
    plt.close()


def plot_correlation_scores(scores, max_offset, best_offset, best_score, output_path='correlation_scores.png'):
    """
    Plots the correlation scores across all tested offsets.

    Args:
        scores: List of correlation scores
        max_offset: Maximum offset tested
        best_offset: The offset with the best score
        best_score: The best correlation score
        output_path: Where to save the plot
    """
    offsets = list(range(-max_offset, max_offset + 1))

    plt.figure(figsize=(12, 6))
    plt.plot(offsets, scores, 'b-', linewidth=2, label='Correlation Score')
    plt.axvline(x=best_offset, color='r', linestyle='--', linewidth=2,
                label=f'Best Offset: {best_offset:+d} (score: {best_score:.3f})')
    plt.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)

    plt.xlabel('Offset (frames)', fontsize=12)
    plt.ylabel('Correlation Score', fontsize=12)
    plt.title('Video Alignment: Correlation Score vs Offset', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)

    # Highlight the best score
    plt.scatter([best_offset], [best_score], color='red', s=100, zorder=5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"📈 Correlation plot saved to: {output_path}")
    plt.close()


def compute_scene_similarity(sigA: np.ndarray, sigB: np.ndarray) -> np.ndarray:
    """
    Computes pairwise similarity between all scenes in two videos.

    Args:
        sigA (np.ndarray): Signature array for video A scenes (N_A x feature_dim)
        sigB (np.ndarray): Signature array for video B scenes (N_B x feature_dim)

    Returns:
        np.ndarray: Similarity matrix (N_A x N_B) where entry [i,j] is the
                    similarity between scene i in video A and scene j in video B.
    """
    N_A, N_B = len(sigA), len(sigB)
    similarity_matrix = np.zeros((N_A, N_B))

    # Normalize signatures
    sigA_norm = (sigA - sigA.mean(1, keepdims=True)) / (sigA.std(1, keepdims=True) + 1e-8)
    sigB_norm = (sigB - sigB.mean(1, keepdims=True)) / (sigB.std(1, keepdims=True) + 1e-8)

    # Compute cosine similarity between all pairs
    for i in range(N_A):
        for j in range(N_B):
            # Cosine similarity
            similarity = np.dot(sigA_norm[i], sigB_norm[j]) / (
                np.linalg.norm(sigA_norm[i]) * np.linalg.norm(sigB_norm[j]) + 1e-8
            )
            similarity_matrix[i, j] = similarity

    return similarity_matrix


def match_scenes_and_compute_offset(scenes_a_idx: np.ndarray, sigA: np.ndarray,
                                   scenes_b_idx: np.ndarray, sigB: np.ndarray,
                                   similarity_threshold: float = 0.7) -> tuple:
    """
    Matches scene changes between two videos and computes the temporal offset.

    Args:
        scenes_a_idx: Frame indices of scene changes in video A
        sigA: Signatures for scene changes in video A
        scenes_b_idx: Frame indices of scene changes in video B
        sigB: Signatures for scene changes in video B
        similarity_threshold: Minimum similarity to consider a match

    Returns:
        tuple: (best_offset, confidence, matches, similarity_matrix)
            - best_offset: The computed offset in frames
            - confidence: Confidence score for the alignment
            - matches: List of (idx_a, idx_b, similarity) tuples for matched scenes
            - similarity_matrix: Full similarity matrix between all scene pairs
    """
    # Compute similarity between all scene pairs
    similarity_matrix = compute_scene_similarity(sigA, sigB)

    print(f"\n  Similarity matrix shape: {similarity_matrix.shape}")
    print(f"  Mean similarity: {similarity_matrix.mean():.3f}")
    print(f"  Max similarity: {similarity_matrix.max():.3f}")

    # Find best matches: for each scene in A, find best match in B
    matches = []
    for i in range(len(scenes_a_idx)):
        best_j = np.argmax(similarity_matrix[i])
        best_sim = similarity_matrix[i, best_j]

        if best_sim >= similarity_threshold:
            matches.append((i, best_j, best_sim))

    if not matches:
        print(f"  ⚠ No scene matches found above threshold {similarity_threshold}")
        return 0, 0.0, matches, similarity_matrix

    print(f"  Found {len(matches)} scene matches above threshold {similarity_threshold}")

    # Compute frame offset for each match
    offsets = []
    for idx_a, idx_b, sim in matches:
        frame_a = scenes_a_idx[idx_a]
        frame_b = scenes_b_idx[idx_b]
        offset = frame_b - frame_a  # How much B is ahead of A
        offsets.append(offset)
        print(f"    Match: Scene A#{idx_a} (frame {frame_a}) ↔ Scene B#{idx_b} (frame {frame_b}) → offset={offset:+d}, sim={sim:.3f}")

    # Use median offset (robust to outliers)
    best_offset = int(np.median(offsets))

    # Confidence: std deviation of offsets (lower = more confident)
    offset_std = np.std(offsets)
    confidence = 1.0 / (1.0 + offset_std)  # Higher confidence when offsets agree

    return best_offset, confidence, matches, similarity_matrix


def visualize_similarity_matrix(similarity_matrix, scenes_a_idx, scenes_b_idx,
                                matches, output_path='similarity_matrix.png'):
    """
    Visualizes the scene similarity matrix with matches highlighted.

    Args:
        similarity_matrix: NxM similarity matrix
        scenes_a_idx: Scene indices for video A
        scenes_b_idx: Scene indices for video B
        matches: List of (idx_a, idx_b, similarity) tuples
        output_path: Where to save the visualization
    """
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot similarity matrix as heatmap
    im = ax.imshow(similarity_matrix, cmap='viridis', aspect='auto', interpolation='nearest')

    # Mark matches with red circles
    if matches:
        match_i = [m[0] for m in matches]
        match_j = [m[1] for m in matches]
        ax.scatter(match_j, match_i, color='red', s=200, facecolors='none',
                  edgecolors='red', linewidths=2, label='Matched scenes')

    # Add colorbar
    plt.colorbar(im, ax=ax, label='Similarity Score')

    # Labels
    ax.set_xlabel('Video B Scene Index', fontsize=12)
    ax.set_ylabel('Video A Scene Index', fontsize=12)
    ax.set_title('Scene Change Similarity Matrix', fontsize=14, fontweight='bold')

    # Add frame numbers as tick labels
    if len(scenes_a_idx) <= 20:
        ax.set_yticks(range(len(scenes_a_idx)))
        ax.set_yticklabels([f"{i}\n(f{scenes_a_idx[i]})" for i in range(len(scenes_a_idx))], fontsize=8)

    if len(scenes_b_idx) <= 20:
        ax.set_xticks(range(len(scenes_b_idx)))
        ax.set_xticklabels([f"{i}\n(f{scenes_b_idx[i]})" for i in range(len(scenes_b_idx))], fontsize=8)

    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"📊 Similarity matrix saved to: {output_path}")
    plt.close()


def visualize_matched_scenes(matches, scenes_a_idx, scenes_a_imgs,
                             scenes_b_idx, scenes_b_imgs,
                             video_a_name, video_b_name,
                             output_path='matched_scenes.png'):
    """
    Visualizes matched scene pairs side-by-side.

    Args:
        matches: List of (idx_a, idx_b, similarity) tuples
        scenes_a_idx: Frame indices for video A
        scenes_a_imgs: Frame images for video A
        scenes_b_idx: Frame indices for video B
        scenes_b_imgs: Frame images for video B
        video_a_name: Name of video A
        video_b_name: Name of video B
        output_path: Where to save the visualization
    """
    if not matches:
        print("⚠ No matches to visualize")
        return

    n_matches = len(matches)

    # Create figure with matches shown side-by-side
    fig = plt.figure(figsize=(16, 2.5 * n_matches))
    gs = GridSpec(n_matches, 3, figure=fig, hspace=0.3, wspace=0.1,
                  width_ratios=[1, 1, 0.15])

    fig.suptitle('Matched Scene Pairs', fontsize=16, fontweight='bold')

    for i, (idx_a, idx_b, similarity) in enumerate(matches):
        frame_a = scenes_a_idx[idx_a]
        frame_b = scenes_b_idx[idx_b]
        offset = frame_b - frame_a

        # Plot frame from video A
        ax_a = fig.add_subplot(gs[i, 0])
        img_a_rgb = cv2.cvtColor(scenes_a_imgs[idx_a], cv2.COLOR_BGR2RGB)
        ax_a.imshow(img_a_rgb)
        ax_a.set_title(f'{video_a_name}\nScene #{idx_a} @ Frame {frame_a}', fontsize=9)
        ax_a.axis('off')

        # Plot frame from video B
        ax_b = fig.add_subplot(gs[i, 1])
        img_b_rgb = cv2.cvtColor(scenes_b_imgs[idx_b], cv2.COLOR_BGR2RGB)
        ax_b.imshow(img_b_rgb)
        ax_b.set_title(f'{video_b_name}\nScene #{idx_b} @ Frame {frame_b}', fontsize=9)
        ax_b.axis('off')

        # Add match info
        ax_info = fig.add_subplot(gs[i, 2])
        ax_info.axis('off')
        info_text = f'Match #{i+1}\n\n'
        info_text += f'Similarity:\n{similarity:.3f}\n\n'
        info_text += f'Offset:\n{offset:+d}'
        ax_info.text(0.1, 0.5, info_text, fontsize=9, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"📊 Matched scenes visualization saved to: {output_path}")
    plt.close()


def main():
    """Main function to run the video alignment process with scene change detection."""
    unrestored_path = "../NewTriAlign/videos/PSYCHOScan_SHORT.mkv"
    restored_path = "../NewTriAlign/videos/PSYCHO_restaured1_SHORT.mkv"

    # Scene detection parameters
    threshold = 30.0  # Adjust this if too many/few cuts are detected
    max_scenes = 20   # Maximum number of scene changes to use

    try:
        print("=" * 70)
        print("VIDEO ALIGNMENT - SCENE CHANGE DETECTION MODE")
        print("=" * 70)

        print("\n1️⃣  Detecting scene changes (film cuts) in videos...")
        scenes_a_idx, scenes_a_imgs, diff_a, _ = detect_scene_changes(
            unrestored_path, threshold=threshold, max_scenes=max_scenes
        )
        scenes_b_idx, scenes_b_imgs, diff_b, _ = detect_scene_changes(
            restored_path, threshold=threshold, max_scenes=max_scenes
        )

        print(f"\n  ✓ Detected {len(scenes_a_idx)} scene changes in '{unrestored_path}'")
        print(f"    Frame indices: {list(scenes_a_idx)}")
        print(f"  ✓ Detected {len(scenes_b_idx)} scene changes in '{restored_path}'")
        print(f"    Frame indices: {list(scenes_b_idx)}")

        # Visualize the scene changes
        print("\n2️⃣  Creating scene change visualization...")
        visualize_scene_changes(
            scenes_a_idx, scenes_a_imgs,
            scenes_b_idx, scenes_b_imgs,
            unrestored_path, restored_path,
            diff_a, diff_b
        )

        # Create signature arrays using only scene change frames for alignment
        print("\n3️⃣  Computing signatures for scene change frames...")
        all_sigs_a = video_signatures(unrestored_path)
        all_sigs_b = video_signatures(restored_path)

        sigA = np.array([all_sigs_a[i] for i in scenes_a_idx])
        sigB = np.array([all_sigs_b[i] for i in scenes_b_idx])

        print(f"  ✓ Signature shapes: A={sigA.shape}, B={sigB.shape}")

    except (IOError, ValueError) as e:
        print(e, file=sys.stderr)
        sys.exit(1)

    print("\n4️⃣  Matching scenes and computing offset...")
    offset, confidence, matches, similarity_matrix = match_scenes_and_compute_offset(
        scenes_a_idx, sigA, scenes_b_idx, sigB,
        similarity_threshold=0.5  # Adjust if needed
    )

    # Visualize similarity matrix
    print("\n5️⃣  Creating visualizations...")
    visualize_similarity_matrix(
        similarity_matrix, scenes_a_idx, scenes_b_idx, matches
    )

    # Visualize matched scene pairs
    visualize_matched_scenes(
        matches, scenes_a_idx, scenes_a_imgs,
        scenes_b_idx, scenes_b_imgs,
        unrestored_path, restored_path
    )

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"\n✅ Best offset (restored vs scan): {offset:+d} frames")
    print(f"   Confidence: {confidence:.3f}")
    print(f"   Matched scenes: {len(matches)}")

    if offset > 0:
        print(f"   → Restored video starts {offset} frames *after* the scan.")
    elif offset < 0:
        print(f"   → Restored video starts {-offset} frames *before* the scan.")
    else:
        print("   → The two videos are already aligned.")

    if matches:
        # Show offset distribution
        offsets = [scenes_b_idx[m[1]] - scenes_a_idx[m[0]] for m in matches]
        print(f"\n📊 Offset distribution from matched scenes:")
        print(f"   Median: {np.median(offsets):.0f} frames")
        print(f"   Mean: {np.mean(offsets):.1f} frames")
        print(f"   Std: {np.std(offsets):.1f} frames")
        print(f"   Range: [{np.min(offsets)}, {np.max(offsets)}]")

    print(f"\n💡 Tips:")
    print(f"   - If no matches found, try lowering similarity_threshold (currently 0.5)")
    print(f"   - If too many/few cuts detected, adjust threshold={threshold}")
    print(f"     (Higher threshold → fewer, stronger cuts; Lower → more cuts)")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
