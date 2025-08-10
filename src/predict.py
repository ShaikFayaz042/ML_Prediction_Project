import os
import cv2
import numpy as np
import joblib
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

class ComponentPredictor:
    REF_SQUARE_MM = 20.0  # Known size of reference square
    
    def __init__(self, model_path):
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.target_columns = model_data['target_columns']
    
    def auto_zoom_correction(self, img: np.ndarray) -> np.ndarray:
        """Smart downscaling for zoomed images"""
        h, w = img.shape[:2]
        if max(h, w) > 4000:  # Very large images
            return cv2.resize(img, (int(w*0.25), int(h*0.25)), interpolation=cv2.INTER_AREA)
        elif max(h, w) > 2000:  # Large images
            return cv2.resize(img, (int(w*0.5), int(h*0.5)), interpolation=cv2.INTER_AREA)
        return img  # Original size

    def detect_reference_square(self, image_path: str) -> float:
        """Detect reference square with multiple fallback methods"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
            
        img = self.auto_zoom_correction(img)
        
        # Method 1: Color-based detection
        try:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lower_white = np.array([0, 0, 200])
            upper_white = np.array([180, 30, 255])
            mask = cv2.inRange(hsv, lower_white, upper_white)
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest)
                if 0.9 <= w/h <= 1.1 and w > 50:  # Square-like and large enough
                    return w
        except:
            pass
        
        # Method 2: Edge-based detection
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest)
                if 0.8 <= w/h <= 1.2 and w > 30:  # More lenient aspect ratio
                    return w
        except:
            pass
        
        # Method 3: Manual selection
        print("\nAutomatic detection failed. Please manually select the 20mm reference square:")
        print("1. Click and drag to draw a rectangle")
        print("2. Press SPACE or ENTER to confirm")
        print("3. Press 'c' to cancel")
        
        cv2.imshow("Select 20mm Reference Square", img)
        roi = cv2.selectROI("Select 20mm Reference Square", img, showCrosshair=True)
        cv2.destroyAllWindows()
        
        if roi == (0, 0, 0, 0):
            raise ValueError("Manual selection cancelled")
        return roi[2]

    def measure_component(self, image_path: str) -> tuple:
        """Measure component dimensions in mm"""
        square_px = self.detect_reference_square(image_path)
        px_per_mm = square_px / self.REF_SQUARE_MM
        
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
            
        img = self.auto_zoom_correction(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("No component found in image")
            
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        width_px = min(rect[1])
        height_px = max(rect[1])
        
        return width_px/px_per_mm, height_px/px_per_mm

    def create_feature_vector(self, width_mm: float, height_mm: float, image_path: str) -> pd.DataFrame:
        """Create input features for the model"""
        filename = os.path.basename(image_path).lower()
        
        features = {
            'measured_width': width_mm,
            'measured_height': height_mm,
            'width_to_height_ratio': width_mm / height_mm,
            'category_encoded': 0,  # Default category
            'type_bolt': 1 if 'bolt' in filename else 0,
            'type_nut': 1 if 'nut' in filename else 0,
            'type_screw': 1 if 'screw' in filename else 0
        }
        
        return pd.DataFrame([features], columns=self.feature_columns)

    def predict(self, image_path: str) -> dict:
        """Make predictions for a component image"""
        try:
            width_mm, height_mm = self.measure_component(image_path)
            features = self.create_feature_vector(width_mm, height_mm, image_path)
            scaled_features = self.scaler.transform(features)
            predictions = self.model.predict(scaled_features)[0]
            
            # Create debug image
            debug_img = cv2.imread(image_path)
            cv2.putText(debug_img, f"W: {width_mm:.1f}mm, H: {height_mm:.1f}mm", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            debug_dir = os.path.join(os.path.dirname(image_path), "debug")
            os.makedirs(debug_dir, exist_ok=True)
            debug_path = os.path.join(debug_dir, "debug_" + os.path.basename(image_path))
            cv2.imwrite(debug_path, debug_img)
            
            return dict(zip(self.target_columns, predictions)), debug_path
            
        except Exception as e:
            return {"error": str(e)}, None

def print_predictions(predictions: dict):
    """Display predictions in a readable format"""
    print("\nPREDICTED SPECIFICATIONS:")
    print("=" * 40)
    for spec, value in predictions.items():
        if spec.startswith('spec_'):
            name = spec[5:].replace('_', ' ').title()
            print(f"{name:<20}: {value:.2f} mm")
    print("=" * 40)

if __name__ == "__main__":
    # Initialize predictor
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "..", "models", "component_predictor.pkl")
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Please train the model first using train_model.py")
        exit()
    
    predictor = ComponentPredictor(model_path)
    
    print("""
    ========================================
    MECHANICAL COMPONENT SPECIFICATION TOOL
    ========================================
    """)
    
    while True:
        image_path = input("\nEnter path to component image (or 'q' to quit): ").strip()
        
        if image_path.lower() == 'q':
            break
            
        if not os.path.exists(image_path):
            print(f"❌ Error: Image not found at {image_path}")
            continue
            
        predictions, debug_path = predictor.predict(image_path)
        
        if "error" in predictions:
            print(f"\n❌ Error: {predictions['error']}")
        else:
            print_predictions(predictions)
            print(f"\nDebug image saved to: {debug_path}")
        
        input("\nPress Enter to analyze another image...")