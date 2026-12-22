import os
import cv2 as cv
import numpy as np
from pathlib import Path
from frontveg.models.depth_wrapper import DepthAnythingWrapper
from frontveg.core.hist_processor import HistogramProcessor
from frontveg.core.valley_processor import ValleyProcessor
from frontveg.core.segmenter import BinarySegmenter
from frontveg.utils.reporting import AnalysisReporter
from frontveg.utils.image_loader import ImageLoader, make_output_filename

class FrontVegPipeline:
    def __init__(self, config):
        self.config = config
        # Initialize sub-modules
        self.depth_model = DepthAnythingWrapper(
            encoder=config.get('encoder', 'vitl'),
            checkpoint_path=config.get('depth_ckpt_path'),
            repo_path=config.get('depth_repo_path') #, 'Depth-Anything-V2'
        )
        self.hist_engine = HistogramProcessor()
        self.valley_engine = ValleyProcessor(
            sigma=config['sigma'],
            peak_dist=config['peak_dist'],
            peak_height=config['peak_height'],
            smooth=config['smoothed']
        )
        self.reporter = AnalysisReporter() 

    def process_folder(self, input_dir, output_root, plot_graphics=False):
        """
        Processes a full folder of images, following your batch normalization logic.
        Supports PNG, JPG, TIF, TIFF, CR3 and other formats via ImageLoader.
        """
        input_path = Path(input_dir)
        
        # Get all supported image formats (PNG, JPG, TIF, TIFF, CR3, etc.)
        from frontveg.utils.image_loader import get_image_files
        images = get_image_files(str(input_path), supported_only=True)
        
        # 1. Generate raw depth maps and find global max for this folder
        raw_depths = []
        valid_images = []
        global_max = 0
        
        print(f"--> Step 1: Depth Estimation for {input_path.name}")
        for img_p in images:
            try:
                # Load image using ImageLoader (handles all formats)
                img = ImageLoader.load_image(str(img_p), return_format="bgr")
                
                if img is None:
                    print(f"    [SKIP] Failed to load {img_p.name}")
                    continue
                
                # print("[DEBUG] PIPELINE: calling depth inference")
                depth = self.depth_model.infer(img)
                raw_depths.append(depth)
                valid_images.append(img_p)
                global_max = max(global_max, depth.max())

                # Save raw depth for reference as lossless PNG (not dependent on
                # the input extension: writing a .jpg here would add JPEG noise).
                depth_dir = Path(output_root) / "depth" / input_path.name
                depth_dir.mkdir(parents=True, exist_ok=True)
                output_filename = make_output_filename(img_p.name, ".png")
                cv.imwrite(str(depth_dir / output_filename), depth)
                
            except Exception as e:
                print(f"    [ERROR] Failed to process {img_p.name}: {str(e)}")
                continue

        # 2. Process each image for thresholding
        print(f"--> Step 2: Thresholding and Mask Generation")
        for idx, (depth, img_p) in enumerate(zip(raw_depths, valid_images)):
            # Normalize & Hist
            clean_depth, hist = self.hist_engine.normalize_and_hist(depth, global_max)
            
            # Find Valley
            analysis = self.valley_engine.find_optimal_threshold(hist)
            
            if analysis:
                threshold = analysis['optimal_threshold']
                mask = BinarySegmenter.apply_threshold(clean_depth, threshold)
                
                # Save Mask as lossless binary PNG so main_final.py loads the exact
                # FrontVeg mask regardless of the input image extension.
                out_dir = Path(output_root) / "masks" / input_path.name
                out_dir.mkdir(parents=True, exist_ok=True)
                output_filename = make_output_filename(img_p.name, ".png")
                cv.imwrite(str(out_dir / output_filename), mask)
                
                # Optional Plotting
                if plot_graphics:
                    plot_path = Path(output_root) / "graphics" / input_path.name / f"hist_{img_p.stem}.png"
                    self.reporter.plot_histogram_analysis(hist, analysis, plot_path, title=f"Analysis: {img_p.name}")
            else:
                print(f"Warning: No threshold found for {img_p.name}")
    


    def predict(self, image_np, sigma=None):
        """
        Inference for a single image (Napari).
        """
        s = sigma if sigma is not None else self.config.get('sigma', 1.1)
        
        # 2. Depth Inference
        depth = self.depth_model.infer(image_np)
        
        # For a single image, the local max is our reference
        current_max = depth.max() 
        
        # 3. Histogram and Normalization
        clean_depth, hist = self.hist_engine.normalize_and_hist(depth, current_max)  
        
        # 4. Valley Search (Automatic Thresholding)
        analysis = self.valley_engine.find_optimal_threshold(hist)
        
        if analysis and 'optimal_threshold' in analysis:
            threshold = analysis['optimal_threshold']
            # On applique le sigma pour ajuster la sensibilité
            mask = (clean_depth > threshold).astype(np.uint8) * 255
        else:
            # Fallback si l'analyse d'histogramme échoue
            mask = (clean_depth > (current_max * 0.5)).astype(np.uint8) * 255
            
        return mask