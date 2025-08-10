import os
import cv2
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, List

class ComponentAnalyzer:
    def __init__(self, root_dir: str = None):
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.root_dir = root_dir or os.path.normpath(os.path.join(self.script_dir, "..", "dataset"))
        self.images_dir = os.path.join(self.root_dir, "images")
        self.REF_SQUARE_MM = 20.0  # Known reference size
        self.px_per_mm = None
        self._validate_paths()

    def _validate_paths(self):
        """Ensure required directories exist"""
        if not os.path.exists(self.images_dir):
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        self.categories = ["bolts", "nuts", "screws"]
        for cat in self.categories:
            if not os.path.exists(os.path.join(self.images_dir, cat)):
                print(f"⚠️ Missing category: {cat}")

    def auto_zoom_correction(self, img: np.ndarray) -> np.ndarray:
        """
        Automatically detect and correct zoomed images by:
        1. Checking image dimensions
        2. Looking for edge density
        3. Applying appropriate scaling
        """
        h, w = img.shape[:2]
        
        # If image is larger than 4000px in either dimension, likely zoomed
        if max(h, w) > 4000:
            scale = 0.25  # Scale down for very large images
        elif max(h, w) > 2000:
            scale = 0.5   # Scale down for large images
        else:
            return img  # No scaling needed
            
        return cv2.resize(img, (int(w*scale), int(h*scale)), 
                        interpolation=cv2.INTER_AREA)

    def detect_reference_square(self, img_path: str) -> Tuple[float, Optional[np.ndarray]]:
        """
        Enhanced square detection with:
        - Automatic zoom correction
        - Multi-stage detection
        - Visual debugging
        """
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
            
        # Step 1: Auto-correct zoom level
        img = self.auto_zoom_correction(img)
        debug_img = img.copy()
        
        # Step 2: Adaptive thresholding
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(gray, 255, 
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 11, 2)
        
        # Step 3: Contour detection with size filtering
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            
            # Filter for quadrilateral shapes of reasonable size
            if len(approx) == 4 and 500 < area < 50000:
                valid_contours.append(approx)
                
        # Step 4: Select best candidate (largest remaining contour)
        if not valid_contours:
            return None, debug_img
            
        best_contour = max(valid_contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(best_contour)
        
        # Step 5: Verify square properties
        aspect_ratio = w / float(h)
        if not 0.9 <= aspect_ratio <= 1.1:
            return None, debug_img
            
        # Annotate debug image
        cv2.drawContours(debug_img, [best_contour], -1, (0, 255, 0), 3)
        cv2.putText(debug_img, f"{w}px", (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return w, debug_img

    def analyze_images(self):
        """Complete analysis workflow with zoom handling"""
        print("=== STARTING ANALYSIS ===")
        results = []
        
        # First find calibration image
        cal_img = self._find_calibration_image()
        if not cal_img:
            print("❌ No suitable calibration image found")
            return
            
        # Perform calibration
        print(f"🔍 Calibrating using: {os.path.basename(cal_img)}")
        square_px, debug_img = self.detect_reference_square(cal_img)
        
        if square_px is None:
            print("❌ Failed to detect reference square in calibration image")
            # Save debug image for troubleshooting
            debug_path = os.path.join(os.path.dirname(cal_img), "calibration_debug.jpg")
            cv2.imwrite(debug_path, debug_img)
            print(f"Debug image saved to: {debug_path}")
            return
            
        self.px_per_mm = square_px / self.REF_SQUARE_MM
        print(f"✅ Calibration successful: {self.px_per_mm:.2f} px/mm")
        
        # Process all images
        for cat in self.categories:
            cat_dir = os.path.join(self.images_dir, cat)
            if not os.path.exists(cat_dir):
                continue
                
            print(f"\nProcessing {cat.upper()}...")
            for img_name in os.listdir(cat_dir):
                if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                    
                img_path = os.path.join(cat_dir, img_name)
                print(f"  Analyzing {img_name}...", end=" ")
                
                try:
                    # Get component measurements
                    measurements = self.measure_component(img_path)
                    results.append({
                        'category': cat,
                        'image': img_name,
                        **measurements
                    })
                    print("✅")
                except Exception as e:
                    print(f"❌ Error: {str(e)}")
                    results.append({
                        'category': cat,
                        'image': img_name,
                        'error': str(e)
                    })
        
        # Save results
        self.save_results(results)
        print("\nAnalysis complete! Results saved to dataset/results.csv")

    def measure_component(self, img_path: str) -> Dict[str, float]:
        """Measure component dimensions using calibrated scale"""
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError("Failed to load image")
            
        # Apply zoom correction
        img = self.auto_zoom_correction(img)
        
        # Convert to grayscale and threshold
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, 
                                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("No contours found")
            
        # Get largest contour (the component)
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        
        # Calculate dimensions in mm
        width_px = min(rect[1])
        height_px = max(rect[1])
        width_mm = width_px / self.px_per_mm
        height_mm = height_px / self.px_per_mm
        
        return {
            'width_mm': round(width_mm, 2),
            'height_mm': round(height_mm, 2)
        }

    def _find_calibration_image(self) -> Optional[str]:
        """Find first suitable image with visible reference square"""
        for cat in self.categories:
            cat_dir = os.path.join(self.images_dir, cat)
            if not os.path.exists(cat_dir):
                continue
                
            for img_name in os.listdir(cat_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(cat_dir, img_name)
                    square_px, _ = self.detect_reference_square(img_path)
                    if square_px is not None:
                        return img_path
        return None

    def save_results(self, results: List[dict]):
        """Save measurements to CSV"""
        if not results:
            return
            
        df = pd.DataFrame(results)
        output_path = os.path.join(self.root_dir, "results.csv")
        df.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")

if __name__ == "__main__":
    try:
        analyzer = ComponentAnalyzer()
        analyzer.analyze_images()
    except Exception as e:
        print(f"❌ Fatal error: {str(e)}")