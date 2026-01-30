import cv2
from matplotlib import pyplot as plt
import numpy as np
from alignment_utils import align_two_images, align_three_images, generate_gradient_difference_mask
from video_utils import extract_frame_with_offset

DEBUG = False
plt.ion()
def plot_gradient_directions(image, neighborhood_size=5, scale=1, threshold=0.0):
    """
    Plot gradient direction vectors at local maxima of gradient magnitude.

    Parameters
    ----------
    image : 2D numpy array
        Grayscale image.
    neighborhood_size : int
        Size of the neighborhood for local maxima detection (must be odd).
    scale : float
        Scaling factor for quiver arrows.
    threshold : float
        Minimum gradient magnitude to consider (filters weak gradients).
    """
    from scipy.ndimage import maximum_filter

    # Compute gradients
    gy, gx = np.gradient(image.astype(np.float32))

    # Compute gradient magnitude
    grad_mag = np.sqrt(gx**2 + gy**2)

    # Find local maxima using maximum filter
    # A pixel is a local maximum if it equals the maximum in its neighborhood
    local_max = maximum_filter(grad_mag, size=neighborhood_size)
    is_local_max = (grad_mag == local_max)

    # Apply threshold to filter out weak gradients
    is_local_max = is_local_max & (grad_mag > threshold)

    # Get coordinates of local maxima
    y_maxima, x_maxima = np.where(is_local_max)

    # Get gradient components at local maxima
    gx_maxima = gx[is_local_max]
    gy_maxima = gy[is_local_max]

    # Plot
    plt.figure(figsize=(8, 8))
    plt.imshow(image, cmap='gray')
    plt.quiver(
        x_maxima, y_maxima,
        gx_maxima, -gy_maxima,   # minus for correct image coordinates
        color='red',
        angles='xy',
        scale_units='xy',
        scale=scale
    )
    plt.axis('off')
    plt.title(f"Gradient Direction Vectors at Local Maxima (n={len(x_maxima)})")
    plt.show()

def calculate_defects_mask(diff_A, diff_B):
    return diff_A * diff_B

def center_crop(img, target_h, target_w):
    """Center crop an image to target dimensions."""
    h, w = img.shape[:2]
    start_y = (h - target_h) // 2
    start_x = (w - target_w) // 2
    return img[start_y:start_y + target_h, start_x:start_x + target_w]

videos = [
    ("./videos/shining_scan_short.mkv", 0),
    ("./videos/shining_restored_copy2-38.mp4", -38),
    ("./videos/shining_restored-46.mkv", -46)
]

# videos = [
#     ("./videos/PsychoScan_SHORT.mkv", 0),
#     ("./videos/PsychoRestaured1_SHORT.mkv", -12),
#     ("./videos/PsychoRestaured2_SHORT.mkv", -15)
# ]


FRAME_NUMBERS = [600]

for FRAME_NUMBER in FRAME_NUMBERS:
    print(FRAME_NUMBER)
    FRAME_NUMBER = 600
    scan_frame = extract_frame_with_offset(videos[0][0], FRAME_NUMBER, videos[0][1])
    restored_frame_1 = extract_frame_with_offset(videos[1][0], FRAME_NUMBER, videos[1][1])
    restored_frame_2 = extract_frame_with_offset(videos[2][0], FRAME_NUMBER, videos[2][1])

    # resize them to all have the same horizontal width

    f, axarr = plt.subplots(1, 3, figsize=(10, 10))
    axarr[0].imshow(cv2.cvtColor(scan_frame, cv2.COLOR_BGR2RGB))
    axarr[0].set_title("Scan Frame")
    axarr[1].imshow(cv2.cvtColor(restored_frame_1, cv2.COLOR_BGR2RGB))
    axarr[1].set_title("Restored Frame 1")
    axarr[2].imshow(cv2.cvtColor(restored_frame_2, cv2.COLOR_BGR2RGB))
    axarr[2].set_title("Restored Frame 2")
    plt.show()


    restored_frame_1_aligned, restored_frame_2_aligned, M2, M3 = align_three_images(
        scan_frame.astype(np.float32) / 255.0,
        restored_frame_1.astype(np.float32) / 255.0,
        restored_frame_2.astype(np.float32) / 255.0,
    )

    restored_frame_1_aligned = restored_frame_1_aligned
    restored_frame_2_aligned = restored_frame_2_aligned
    scan_frame = scan_frame

    # Center crop all to smallest original dimensions
    min_h = min(scan_frame.shape[0], restored_frame_1.shape[0], restored_frame_2.shape[0])
    min_w = min(scan_frame.shape[1], restored_frame_1.shape[1], restored_frame_2.shape[1])
    print(min_h, min_w)
    # scan_frame = center_crop(scan_frame, min_h, min_w)
    # restored_frame_1_aligned = center_crop(restored_frame_1_aligned, min_h, min_w)
    # restored_frame_2_aligned = center_crop(restored_frame_2_aligned, min_h, min_w)

    f, axarr = plt.subplots(1, 3, figsize=(10, 10))
    axarr[0].imshow(cv2.cvtColor(scan_frame, cv2.COLOR_BGR2RGB))
    axarr[0].set_title("Scan Frame")
    axarr[1].imshow(cv2.cvtColor((restored_frame_1_aligned * 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
    axarr[1].set_title("Restored Frame 1 Aligned")
    axarr[2].imshow(cv2.cvtColor((restored_frame_2_aligned * 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
    axarr[2].set_title("Restored Frame 2 Aligned")
    plt.show()



    restored_frame_2_aligned_w1 = align_two_images( restored_frame_1_aligned,restored_frame_2.astype(np.float32) / 255.0,)[0]

    diff_mask_scan_1 = generate_gradient_difference_mask(scan_frame.astype(np.float32) / 255.0, restored_frame_1_aligned)
    diff_mask_scan_2 = generate_gradient_difference_mask(scan_frame.astype(np.float32) / 255.0, restored_frame_2_aligned)
    diff_mask_1_2 = generate_gradient_difference_mask(restored_frame_1_aligned, restored_frame_2_aligned)

    diff_mask_1_w2 = generate_gradient_difference_mask(restored_frame_1_aligned, restored_frame_2_aligned_w1)
    # diff_mask_1_w2 = center_crop(diff_mask_1_w2, min_h, min_w)
    from matplotlib.colors import TwoSlopeNorm
    cmap = "seismic"

    diff_mask_scan_1_thr = diff_mask_scan_1 > 0.10
    diff_mask_scan_2_thr = diff_mask_scan_2 > 0.10

    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    f, axarr = plt.subplots(3,3, figsize=(10, 15), sharex=True, sharey=True)
    f.suptitle("TEST OPERACIONS [FRAME NUMBER="+str(FRAME_NUMBER)+"]")
    axarr[0][0].imshow(diff_mask_scan_1, cmap=cmap, norm=norm)
    axarr[0][0].set_title("Gradient Diff Mask: Scan vs Restored 1")
    axarr[0][1].imshow(diff_mask_scan_2, cmap=cmap, norm=norm)
    axarr[0][1].set_title("Gradient Diff Mask: Scan vs Restored 2")
    axarr[0][2].imshow(diff_mask_1_w2, cmap=cmap, norm=norm)
    axarr[0][2].set_title("Gradient Diff Mask: Restored 1 vs Restored 2 (1 aligned w2)")
    axarr[1][0].imshow(diff_mask_scan_1-diff_mask_scan_2, cmap=cmap, norm=norm)
    axarr[1][0].set_title("0,0 - 0,1")
    axarr[1][1].imshow((diff_mask_scan_2-diff_mask_1_w2), cmap=cmap, norm=norm)
    axarr[1][1].set_title("0,1 - 0,2")
    resta = diff_mask_scan_1-diff_mask_1_w2
    resta_pos = np.where(resta > 0.2, resta, 0)
    axarr[1][2].imshow(resta_pos, cmap=cmap, norm=norm)
    axarr[1][2].set_title("0,0 - 0,2")
    thr = 0.15
    resta = (diff_mask_scan_1-diff_mask_scan_2)
    resta_pos = np.where(resta < 0.2, resta, 0)
    resta_pos.shape
    axarr[2][0].imshow(diff_mask_scan_1 - resta, cmap="seismic",norm=norm)
    axarr[2][0].set_title("0,0 - ((0,0 - 0,1) < thr=0.20)")
    cmap="gray"
    axarr[2][1].imshow(((diff_mask_scan_2-diff_mask_1_w2) > thr) * ((diff_mask_scan_1-diff_mask_1_w2) > thr), cmap=cmap)
    axarr[2][1].set_title("(0,1 - 0,2) AND (0,0 - 0,2) thr=0.20")
    scan_frame = cv2.cvtColor(scan_frame, cv2.COLOR_BGR2RGB)
    axarr[2][2].imshow(scan_frame)
    axarr[2][2].set_title("SCAN FRAME")
    # axarr[2][2].imshow(((diff_mask_scan_1-diff_mask_scan_2) > thr) * ((diff_mask_scan_1-diff_mask_1_w2) > thr), cmap=cmap)


    plt.show()

# create another visualization where you superinpose (diff_mask_scan_2-diff_mask_1_w2) > thr) * ((diff_mask_scan_1-diff_mask_1_w2) > thr on the scan_frame
factor = 2
# resta_pos_8 = resta_pos[::factor, ::factor]
resta_pos_8 = cv2.resize(resta_pos,dsize=None, fx=1/factor, fy=1/factor, interpolation=cv2.INTER_CUBIC)
resized_resta_pos_8 = cv2.resize(resta_pos_8,dsize=None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)

height, width = resta_pos_8.shape
new_img = np.zeros((height*factor, width*factor, 3))
new_img[:,:,0] = resized_resta_pos_8
new_img[:,:,1] = resta_pos
f, axarr = plt.subplots(1, 3, figsize=(10, 10), sharex=True, sharey=True)
axarr[0].imshow(new_img)
# plt.imshow(resta_pos, cmap="seismic", norm=norm)
axarr[1].imshow(scan_frame)
axarr[2].imshow(resta_pos, norm=norm, cmap="seismic")
if DEBUG:
    f, axarr = plt.subplots(1, 3, figsize=(10, 10))
    axarr[0].imshow(cv2.cvtColor(scan_frame, cv2.COLOR_BGR2RGB))
    axarr[0].set_title("Scan Frame")
    axarr[1].imshow(cv2.cvtColor((restored_frame_1_aligned * 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
    axarr[1].set_title("Restored Frame 1 Aligned")
    axarr[2].imshow(cv2.cvtColor((restored_frame_2_aligned * 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
    axarr[2].set_title("Restored Frame 2 Aligned")
    plt.show()


diff_mask_scan_1 = generate_gradient_difference_mask(scan_frame.astype(np.float32) / 255.0, restored_frame_1_aligned)
diff_mask_scan_2 = generate_gradient_difference_mask(scan_frame.astype(np.float32) / 255.0, restored_frame_2_aligned)
diff_mask_1_2 = generate_gradient_difference_mask(restored_frame_1_aligned, restored_frame_2_aligned)

f, axarr = plt.subplots(1, 3, figsize=(10, 10))

defects_scan = calculate_defects_mask(diff_mask_scan_1, diff_mask_scan_2)
defects_r1 = calculate_defects_mask(diff_mask_scan_1, diff_mask_1_2)
defects_r2 = calculate_defects_mask(diff_mask_scan_2, diff_mask_1_2)

cmap = "plasma"

f, axarr = plt.subplots(2, 3, figsize=(10, 10))
axarr[0][0].imshow(diff_mask_scan_1, cmap=cmap)
axarr[0][0].set_title("Gradient Diff Mask: Scan vs Restored 1")
axarr[0][1].imshow(diff_mask_scan_2, cmap=cmap)
axarr[0][1].set_title("Gradient Diff Mask: Scan vs Restored 2")
axarr[0][2].imshow(diff_mask_1_2, cmap=cmap)
axarr[0][2].set_title("Gradient Diff Mask: Restored 1 vs Restored 2")
axarr[1][0].imshow(defects_scan, cmap=cmap)
axarr[1][0].set_title("Defects Mask: Scan")
axarr[1][1].imshow(defects_r1, cmap=cmap)
axarr[1][1].set_title("Defects Mask: Restored 1")
axarr[1][2].imshow(defects_r2, cmap=cmap)
axarr[1][2].set_title("Defects Mask: Restored 2")
plt.show()

