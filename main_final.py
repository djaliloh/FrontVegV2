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
from frontveg.utils.image_loader import ImageLoader, get_image_files, convert_output_filename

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
                        
                        # Get FrontVeg Mask (Mask1)
                        fv_mask_p = output_root / "temp_frontveg" / "masks" / subdir.name / img_p.name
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
                            id_map_raw = np.zeros(rgb_np.shape[:2], dtype=np.int32)
                        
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

                        # Convert CR3/RAW filenames to PNG for output (OpenCV can't write RAW formats)
                        output_filename = convert_output_filename(img_p.name, target_format="png")

                        cv2.imwrite(str(paths["sam3_only_overlay"] / output_filename), colored_sam3_only_overlay)
                        cv2.imwrite(str(paths["sam3_id_maps"] / output_filename), id_map_raw.astype(np.uint16))
                        # Save pure binary SAM3 mask (0 or 255)
                        cv2.imwrite(str(paths["sam3_binary"] / output_filename), sam3_binary)

                        cv2.imwrite(str(paths["sam3_overlay_finalmask"] / output_filename), colored_overlay)
                        cv2.imwrite(str(paths["masks"] / output_filename), final_mask)
                        cv2.imwrite(str(paths["id_maps"] / output_filename), final_id_map.astype(np.uint8))
                        cv2.imwrite(str(paths["colored_finalid_on_input_rgb"] / output_filename), colored_finalid_overlay_rgb)
                        # cv2.imwrite(str(paths["rgb_cutout"] / output_filename), cv2.cvtColor(final_rgb_cutout, cv2.COLOR_RGB2BGR))
                        
                        
                    except Exception as e:
                        print(f"    ! Error processing {img_p.name}: {str(e)}")
                        continue
                    
         
    end = time.time()
    elapsed = end - start
    print(f"\n  Total Execution Time: {elapsed:.2f} seconds = {elapsed/60:.2f} minutes")
    print(f"\n[DONE] Pipeline finished. Results are in: {args.output}")

if __name__ == "__main__":
    main()