import cv2
import numpy as np
from matplotlib import pyplot as plt

def align_two_images(tgt, src, ):
    """
    Align the source image to the target image using ECC alignment.

    Args:
        src: Source image to be aligned (BGR color, float32, 0-1 range)
        tgt: Target image to align to (BGR color, float32, 0-1 range)

    Returns:
        aligned: Aligned source image (BGR color)
        M: Transformation matrix (None if alignment failed)
    """
    # Convert to grayscale for ECC computation
    src_gray = cv2.cvtColor((src * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    tgt_gray = cv2.cvtColor((tgt * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)

    # Ensure images have the same size
    if src.shape[:2] != tgt.shape[:2]:
        src_resized = cv2.resize(src, (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_LINEAR)
        src_gray = cv2.resize(src_gray, (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        src_resized = src

    # Affine motion model
    warp_mode = cv2.MOTION_AFFINE
    M = np.eye(2, 3, dtype=np.float32)

    # Termination criteria
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 5000, 1e-6)

    try:
        # Run ECC algorithm on grayscale
        cc, M = cv2.findTransformECC(src_gray, tgt_gray, M, warp_mode, criteria, None, 1)

        if cc < 0.5:
            return cv2.resize(src, (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_LINEAR), None

        h, w = tgt.shape[:2]
        aligned = cv2.warpAffine(src_resized, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

        return aligned, M

    except cv2.error as e:
        print(f"ECC alignment failed: {e}, falling back to resize")
        return None, None


def align_three_images(img1, img2, img3):
    """
    Align the second and third images to the first image.

    Args:
        img1: Reference image (BGR color, float32, 0-1 range)
        img2: Second image to align to img1 (BGR color, float32, 0-1 range)
        img3: Third image to align to img1 (BGR color, float32, 0-1 range)

    Returns:
        img2_aligned: Second image aligned to first (BGR color)
        img3_aligned: Third image aligned to first (BGR color)
        M2: Transformation matrix for img2 (None if alignment failed)
        M3: Transformation matrix for img3 (None if alignment failed)
    """
    img2_aligned, M2 = align_two_images(img1, img2)
    img3_aligned, M3 = align_two_images(img1, img3)

    return img2_aligned, img3_aligned, M2, M3


def generate_gradient_difference_mask(img1, img2):
    """
    Generate a gradient difference mask between two images.

    Computes the Sobel gradients of both images and returns the normalized
    absolute difference of their gradient magnitudes.

    Args:
        img1: First image (BGR color, float32, 0-1 range)
        img2: Second image (BGR color, float32, 0-1 range), should be aligned to img1

    Returns:
        diff_map_normalized: Normalized gradient difference map (float32, 0-1 range)
    """
    # Convert to grayscale for gradient computation
    img1_gray = cv2.cvtColor((img1 * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    img2_gray = cv2.cvtColor((img2 * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Compute gradient magnitudes for img1
    img1_grad_x = cv2.Sobel(img1_gray, cv2.CV_64F, 1, 0, ksize=3)
    img1_grad_y = cv2.Sobel(img1_gray, cv2.CV_64F, 0, 1, ksize=3)
    img1_grad_mag = np.sqrt(img1_grad_x**2 + img1_grad_y**2)

    # Compute gradient magnitudes for img2
    img2_grad_x = cv2.Sobel(img2_gray, cv2.CV_64F, 1, 0, ksize=3)
    img2_grad_y = cv2.Sobel(img2_gray, cv2.CV_64F, 0, 1, ksize=3)
    img2_grad_mag = np.sqrt(img2_grad_x**2 + img2_grad_y**2)

    # Compute gradient difference map
    diff_map = img1_grad_mag - img2_grad_mag
    # diff_map_normalized = diff_map / (np.max(diff_map) + 1e-8)

    return diff_map


if __name__ == "__main__":
    ref = cv2.imread("./extracted_frames/restored_frame_0354.png")
    scan = cv2.imread("./extracted_frames/scan_frame_0400.png")

    aligned = align_two_images(scan.astype(np.float32) / 255.0, ref.astype(np.float32) / 255.0)[0]

    plt.imshow(aligned)
    plt.show()
