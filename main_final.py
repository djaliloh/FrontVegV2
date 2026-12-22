from pandas.io import parsers
import os
import sys
import argparse
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import warnings
import time

sys.path.append(str(Path(__file__).resolve().parent / "src"))  

# our modules
from frontveg.core.pipeline import FrontVegPipeline
from frontveg.models.sam3_wrapper import SAM3Predictor
from frontveg.core.sam3_tiler import SAM3TiledInference
from frontveg.core.post_processor import PostProcessor
from frontveg.utils.visualization import Visualizer
from frontveg.utils.image_loader import ImageLoader, get_image_files, make_output_filename


def save_instance_id_map(path, id_map):
    """
    Save an instance ID map as a single-channel 16-bit lossless TIFF.

    Why TIFF/uint16 instead of the input extension (.jpg) or uint8:
    - JPEG treats ID values as intensities and creates intermediate IDs /
      ringing specks around every instance boundary.
    - uint8 wraps IDs >255 (leading to duplicate IDs for distinct leaves/fruits).
    - 16-bit TIFF is lossless, keeps every ID in 0..65535, and preserves exact
      mask boundaries/areas. ID 0 is the background; non-zero = instance ID.

    The file is re-read after writing to guarantee that the stored IDs are
    bit-exact (no silent 8-bit/JPEG conversion by OpenCV).
    """
    path = Path(path)
    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError(f"Instance ID maps must be written as .tif/.tiff, got: {path}")

    arr = np.asarray(id_map)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D instance ID map, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"Expected an integer instance ID map, got dtype {arr.dtype}")
    if arr.size:
        vmin, vmax = int(arr.min()), int(arr.max())
        if vmin < 0 or vmax > np.iinfo(np.uint16).max:
            raise ValueError(f"Instance IDs must be in 0..65535, got {vmin}..{vmax}")

    arr16 = arr.astype(np.uint16, copy=False)
    # IMWRITE_TIFF_COMPRESSION=8 is lossless Deflate compression.
    ok = cv2.imwrite(str(path), arr16, [cv2.IMWRITE_TIFF_COMPRESSION, 8])
    if not ok:
        raise IOError(f"Failed to write instance ID map: {path}")

    saved = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (saved is None or saved.dtype != np.uint16 or saved.shape != arr16.shape
            or not np.array_equal(saved, arr16)):
        raise IOError(f"TIFF verification failed (expected exact uint16 IDs): {path}")


def save_lossless_image(path, image):
    """Write a non-ID-map output (binary mask / overlay) and fail loudly on error."""
    path = Path(path)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Failed to write image: {path}")


def main():
    parser = argparse.ArgumentParser(description="Master Pipeline: FrontVeg + SAM3")
    
    # Paths
    parser.add_argument("--input", type=str, required=True, help="Path to raw RGB images")
    parser.add_argument("--output", type=str, default="output_final", help="Final output directory")

    # DepthAnything Params
    parser.add_argument("--encoder", type=str, default="vitl")
    parser.add_argument("--depth_ckpt_path", type=str, default="checkpoints/depthanything_ckpts", help="Path to DepthAnything checkpoints")
    parser.add_argument("--depth_repo_path", type=str, default="external/Depth-Anything-V2", help="Path to Depth Anything repository")
    
    # FrontVeg Params
    parser.add_argument("--sigma", type=float, default=1.1)
    parser.add_argument("--peak_dist", type=int, default=8)
    parser.add_argument("--peak_height", type=float, default=0.5)
    parser.add_argument("--smoothed", action="store_true")

    # SAM3 Params
    parser.add_argument("--sam3_ckpt", type=str, required=True, help="Path to SAM3 .pt file")
    parser.add_argument("--sam3_prompt", type=str, default="leaf", help="Text prompt for SAM3")
    parser.add_argument("--sam3_tile_size", type=int, default=640)
    parser.add_argument("--sam3_conf_threshold", type=float, default=0.35)
    parser.add_argument("--sam3_overlap", type=float, default=0.50)
    parser.add_argument("--sam3_max_tile_ratio", type=float, default=0.55)

    # GMA parameters
    parser.add_argument("--bbox_iou_threshold", type=float, default=0.05)
    parser.add_argument("--mask_iou_threshold", type=float, default=0.10)
    
    args = parser.parse_args()

    # --- 1. INITIALIZATION ---
    config = vars(args) 
    
    # Load Models
    print(">>> Loading FrontVeg (Depth) and SAM3 models...")
    
    start = time.time()

    frontveg_pipe = FrontVegPipeline(config)
    sam3_model = SAM3Predictor(checkpoint_path=args.sam3_ckpt, conf_threshold=args.sam3_conf_threshold)
    sam3_tiler = SAM3TiledInference(sam3_model, args.sam3_tile_size, args.sam3_overlap, args.sam3_max_tile_ratio, 
    args.bbox_iou_threshold, args.mask_iou_threshold
    )
    post_proc = PostProcessor()


    input_path = Path(args.input)
    output_root = Path(args.output)

    subdirs = [p for p in input_path.iterdir() if p.is_dir()]
    if not subdirs: subdirs = [input_path]

    # --- 2. EXECUTION ---
    for subdir in subdirs:
        print(f"\n--- Processing Subdirectory: {subdir.name} ---")
        
        frontveg_pipe.process_folder(str(subdir), output_root / "temp_frontveg", plot_graphics=True)
        
        # Get all supported image formats (PNG, JPG, TIF, TIFF, CR3, etc.)
        images = get_image_files(str(subdir), supported_only=True)
        
        if not images:
            print(f"    ! No supported images found in {subdir.name}")
            continue
        
        for ix, img_p in enumerate(images):
                    try:
                        print(f"--> Step 3 [Fusing]: {img_p.name}  ({ix+1}/{len(images)})")
                        
                        # Load image with automatic format detection
                        rgb_np = ImageLoader.load_image(str(img_p), return_format="rgb")
                        
                        if rgb_np is None:
                            print(f"    ! Failed to load image: {img_p.name}")
                            continue
                        
                        if len(rgb_np.shape) != 3 or rgb_np.shape[2] not in [3, 4]:
                            print(f"    ! Invalid image format (not RGB): {img_p.name}")
                            continue
                        
                        # Get FrontVeg Mask (Mask1). pipeline.py now writes temporary
                        # masks as lossless PNG regardless of the input extension.
                        fv_mask_p = (output_root / "temp_frontveg" / "masks" / subdir.name
                                     / make_output_filename(img_p.name, ".png"))
                        if not fv_mask_p.exists(): 
                            print(f"    ! FrontVeg mask not found: {fv_mask_p.name}")
                            continue
                        mask_fv = cv2.imread(str(fv_mask_p), cv2.IMREAD_GRAYSCALE)
                        
                        if mask_fv is None:
                            print(f"    ! Failed to load FrontVeg mask: {img_p.name}")
                            continue

                        #  Get SAM3 ID Map
                        pil_img = ImageLoader.load_pil_image(str(img_p))
                        if pil_img is None:
                            print(f"    ! Failed to load image for SAM3: {img_p.name}")
                            continue
                        
                        id_map_raw, _ = sam3_tiler.process(pil_img, prompt=args.sam3_prompt)
                        if id_map_raw is None: 
                            print(f"    ! SAM3 found nothing for {img_p.name}, generating blank outputs.")
                            # uint16 everywhere so the blank ID map has the same type as
                            # the SAM3 output and final map.
                            id_map_raw = np.zeros(rgb_np.shape[:2], dtype=np.uint16)
                        
                        # Get SAM3 binary mask directly from instance ID map
                        sam3_binary = (id_map_raw > 0).astype(np.uint8) * 255

                        final_id_map, final_mask = post_proc.get_final_colored_map(id_map_raw, mask_fv)

                        final_rgb_cutout = post_proc.apply_overlay(rgb_np, final_mask)
                        colored_overlay = Visualizer.create_overlay(final_rgb_cutout, final_id_map, alpha=0.5)
                        
                        colored_sam3_only_overlay = Visualizer.create_overlay(rgb_np, id_map_raw, alpha=0.5)
                        colored_finalid_overlay_rgb = Visualizer.create_overlay(rgb_np, final_id_map, alpha=0.5)

                        # output paths
                        paths = {
                            "sam3_only_overlay": output_root / "sam3_only_overlay" / subdir.name, # new
                            "sam3_id_maps": output_root / "sam3_id_maps" / subdir.name, # new
                            "sam3_binary": output_root / "sam3_binary" / subdir.name,  # new

                            "sam3_overlay_finalmask": output_root / "sam3_overlay_finalmask" / subdir.name,
                            "masks": output_root / "final_masks" / subdir.name,
                            "id_maps": output_root / "final_id_maps" / subdir.name,
                            "colored_finalid_on_input_rgb": output_root / "colored_finalid_overlay_input_rgb" / subdir.name
                        }
                        
                        for d in paths.values(): d.mkdir(parents=True, exist_ok=True)

                        # Output names use forced extensions independent of the input
                        # extension: .tif for instance ID maps, .png for binary masks
                        # and overlays (lossless).
                        output_stem = Path(img_p.name).stem
                        id_map_filename = f"{output_stem}.tif"
                        image_filename = f"{output_stem}.png"

                        # Visualizations / binary masks: lossless PNG (a .jpg output
                        # would make binary mask edges lossy).
                        save_lossless_image(paths["sam3_only_overlay"] / image_filename, colored_sam3_only_overlay)
                        save_lossless_image(paths["sam3_binary"] / image_filename, sam3_binary)
                        save_lossless_image(paths["sam3_overlay_finalmask"] / image_filename, colored_overlay)
                        save_lossless_image(paths["masks"] / image_filename, final_mask)
                        save_lossless_image(paths["colored_finalid_on_input_rgb"] / image_filename, colored_finalid_overlay_rgb)

                        # Instance ID maps: 16-bit lossless TIFF. Never cast final_id_map
                        # to uint8 (IDs >255 wraparound) and never write them as JPEG.
                        save_instance_id_map(paths["sam3_id_maps"] / id_map_filename, id_map_raw)
                        save_instance_id_map(paths["id_maps"] / id_map_filename, final_id_map)
                        # cv2.imwrite(str(paths["rgb_cutout"] / image_filename), cv2.cvtColor(final_rgb_cutout, cv2.COLOR_RGB2BGR))
                        
                        
                    except Exception as e:
                        print(f"    ! Error processing {img_p.name}: {str(e)}")
                        continue
                    
         
    end = time.time()
    elapsed = end - start
    print(f"\n  Total Execution Time: {elapsed:.2f} seconds = {elapsed/60:.2f} minutes")
    print(f"\n[DONE] Pipeline finished. Results are in: {args.output}")

if __name__ == "__main__":
    main()