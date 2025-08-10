import os
import cv2
import numpy as np
import joblib
import pandas as pd
import time
import warnings

warnings.filterwarnings('ignore')

class LiveComponentPredictor:
    REF_SQUARE_MM = 20.0  # Known size of reference square
    
    def __init__(self, model_path):
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.target_columns = model_data['target_columns']
        self.last_prediction = None
        self.last_prediction_time = 0
        self.prediction_cooldown = 3  # Seconds between predictions
    
    def auto_zoom_correction(self, img: np.ndarray) -> np.ndarray:
        """Smart downscaling for zoomed images"""
        h, w = img.shape[:2]
        if max(h, w) > 4000:  # Very large images
            return cv2.resize(img, (int(w*0.25), int(h*0.25)), 0.25)
        elif max(h, w) > 2000:  # Large images
            return cv2.resize(img, (int(w*0.5), int(h*0.5)), 0.5)
        return img, 1.0  # Original size

    def detect_reference_square(self, img: np.ndarray) -> float:
        """Detect reference square in live frame"""
        try:
            # Method 1: Color-based detection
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
                    
            # Method 2: Edge-based detection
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
        
        return None

    def detect_component_type(self, img: np.ndarray, box: np.ndarray) -> str:
        """Automatically detect component type (bolt, nut, screw)"""
        try:
            # Crop to component region
            x, y, w, h = cv2.boundingRect(box)
            cropped = img[y:y+h, x:x+w]
            
            # Convert to grayscale and threshold
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # Detect contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return "unknown"
                
            # Find largest contour
            largest = max(contours, key=cv2.contourArea)
            
            # Calculate solidity (area vs convex hull area)
            hull = cv2.convexHull(largest)
            area = cv2.contourArea(largest)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            
            # Calculate aspect ratio
            _, _, w, h = cv2.boundingRect(largest)
            aspect_ratio = float(w) / h if h > 0 else 0
            
            # Detect holes (nuts usually have central holes)
            hole_detected = False
            if len(contours) > 1:
                for cnt in contours:
                    if cv2.contourArea(cnt) < area * 0.5:  # Smaller contour inside
                        hole_detected = True
                        break
            
            # Classification rules
            if hole_detected and solidity < 0.8:
                return "nut"
            elif aspect_ratio > 2 or aspect_ratio < 0.5:
                return "bolt"
            else:
                return "screw"
                
        except Exception as e:
            print(f"Type detection error: {str(e)}")
            return "unknown"

    def measure_component(self, img: np.ndarray) -> tuple:
        """Measure component dimensions in mm from live frame"""
        # Detect reference square
        square_px = self.detect_reference_square(img)
        if square_px is None:
            return None, None, None, None
            
        px_per_mm = square_px / self.REF_SQUARE_MM
        
        # Process image for component measurement
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None, None, None
            
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        width_px = min(rect[1])
        height_px = max(rect[1])
        
        # Detect component type
        comp_type = self.detect_component_type(img, box)
        
        return width_px/px_per_mm, height_px/px_per_mm, box, comp_type

    def create_feature_vector(self, width_mm: float, height_mm: float, comp_type: str) -> pd.DataFrame:
        """Create input features for the model"""
        features = {
            'measured_width': width_mm,
            'measured_height': height_mm,
            'width_to_height_ratio': width_mm / height_mm,
            'category_encoded': 0,
            'type_bolt': 1 if comp_type == 'bolt' else 0,
            'type_nut': 1 if comp_type == 'nut' else 0,
            'type_screw': 1 if comp_type == 'screw' else 0
        }
        
        return pd.DataFrame([features], columns=self.feature_columns)

    def predict_live(self, frame: np.ndarray) -> np.ndarray:
        """Process live frame and make predictions"""
        current_time = time.time()
        
        # Only process if cooldown has passed
        if current_time - self.last_prediction_time < self.prediction_cooldown:
            return frame
        
        # Process frame
        processed_img, scale_factor = self.auto_zoom_correction(frame)
        result = self.measure_component(processed_img)
        
        if result[0] is None:  # Measurement failed
            return frame
            
        width_mm, height_mm, component_box, comp_type = result
        
        try:
            # Create features and predict
            features = self.create_feature_vector(width_mm, height_mm, comp_type)
            scaled_features = self.scaler.transform(features)
            predictions = self.model.predict(scaled_features)[0]
            
            # Store prediction
            self.last_prediction = {
                'type': comp_type,
                'width': width_mm,
                'height': height_mm,
                'specs': dict(zip(self.target_columns, predictions))
            }
            self.last_prediction_time = current_time
            
            # Scale box coordinates back to original frame
            if scale_factor != 1.0:
                component_box = (component_box / scale_factor).astype(int)
            
            # Draw component bounding box and info
            cv2.drawContours(frame, [component_box], 0, (0, 255, 0), 2)
            cv2.putText(frame, f"{comp_type}: {width_mm:.1f}x{height_mm:.1f}mm", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
        except Exception as e:
            print(f"Prediction error: {str(e)}")
        
        return frame

    def get_last_prediction(self):
        """Get last successful prediction"""
        return self.last_prediction

def print_predictions(prediction: dict):
    """Display predictions in a readable format"""
    if not prediction:
        print("No prediction available")
        return
        
    print("\nPREDICTED SPECIFICATIONS:")
    print("=" * 40)
    print(f"Component Type: {prediction['type'].upper()}")
    print(f"Dimensions: {prediction['width']:.1f} x {prediction['height']:.1f} mm")
    print("-" * 40)
    for spec, value in prediction['specs'].items():
        if spec.startswith('spec_'):
            name = spec[5:].replace('_', ' ').title()
            print(f"{name:<20}: {value:.2f} mm")
    print("=" * 40)

def main():
    # Initialize predictor
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "..", "models", "component_predictor.pkl")
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Please train the model first using train_model.py")
        return
    
    predictor = LiveComponentPredictor(model_path)
    
    print("""
    ========================================
    LIVE COMPONENT SCANNING TOOL
    ========================================
    """)
    
    # Set up DroidCam connection with validation
    while True:
        droidcam_ip = input("Enter DroidCam IP [192.168.0.100]: ").strip() or "192.168.0.100"
        if '.' in droidcam_ip and all(part.isdigit() for part in droidcam_ip.split('.') if part):
            break
        print("❌ Invalid IP address format. Please enter a valid IP like '10.122.33.91'")
    
    while True:
        droidcam_port = input("Enter DroidCam port [4747]: ").strip() or "4747"
        if droidcam_port.isdigit() and 1 <= int(droidcam_port) <= 65535:
            break
        print("❌ Invalid port. Must be between 1-65535")
    
    droidcam_url = f"http://{droidcam_ip}:{droidcam_port}/video"
    
    # Start video capture
    cap = cv2.VideoCapture(droidcam_url)
    if not cap.isOpened():
        print(f"❌ Failed to connect to DroidCam at {droidcam_url}")
        print("Ensure:")
        print("- DroidCam is running on your phone")
        print("- Computer and phone are on same network")
        print("- IP and port match DroidCam settings")
        print("- No firewall blocking connection")
        return
    
    print("\nLIVE SCANNING ACTIVE")
    print("Press 'p' to show last prediction")
    print("Press 'q' to quit")
    
    cv2.namedWindow("Component Scanner", cv2.WINDOW_NORMAL)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Frame capture error. Check DroidCam connection")
            break
        
        # Process frame and detect components
        processed_frame = predictor.predict_live(frame)
        
        # Display cooldown timer
        cooldown_left = predictor.prediction_cooldown - (time.time() - predictor.last_prediction_time)
        if cooldown_left > 0:
            timer_text = f"Next scan: {cooldown_left:.1f}s"
            cv2.putText(processed_frame, timer_text, (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display frame
        cv2.imshow("Component Scanner", processed_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            prediction = predictor.get_last_prediction()
            if prediction:
                print_predictions(prediction)
            else:
                print("No prediction available yet")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()