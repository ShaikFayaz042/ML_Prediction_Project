import cv2
import numpy as np
import os

def process_image(image_path):
    # Load image
    image = cv2.imread("./images/img_1.jpg")
    if image is None:
        print(f"Error: Could not load image {image}")
        return
    
    orig = image.copy()
    height, width = image.shape[:2]
    
    # Preprocessing pipeline
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Find contours
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    
    # Initialize reference variables
    ref_square = None
    pixels_per_mm = None
    
    # Process contours
    for contour in contours:
        # Skip small contours (adjust based on image resolution)
        if cv2.contourArea(contour) < 1000:
            continue
            
        # Get rotated bounding box
        rect = cv2.minAreaRect(contour)
        (x, y), (w, h), angle = rect
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        
        # Calculate aspect ratio and vertex count
        aspect_ratio = min(w, h) / max(w, h)
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        
        # Identify reference square (2x2 cm)
        if aspect_ratio > 0.85 and len(approx) == 4:
            pixel_length = (w + h) / 2.0
            pixels_per_mm = pixel_length / 20.0  # 2cm = 20mm
    
            ref_square = rect
            cv2.drawContours(image, [box], 0, (0, 255, 0), 3)
            cv2.putText(image, f"REF: 20.00x20.00 mm", (int(x), int(y-10)),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            break
    
    # Measurement results list
    measurements = []
    
    # Measure objects if reference was found
    if pixels_per_mm:
        for contour in contours:
            if cv2.contourArea(contour) < 1000:
                continue
                
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            
            # Skip reference square
            if ref_square and np.allclose(box, cv2.boxPoints(ref_square), atol=5):
                continue
                
            # Calculate dimensions in mm
            (x, y), (w, h), angle = rect
            
            # To:
            width_mm = (w / pixels_per_mm)
            height_mm = (h / pixels_per_mm)
            
            # Draw object bounding box and label
            cv2.drawContours(image, [box], 0, (0, 0, 255), 2)
            dim_text = f"{width_mm:.2f}x{height_mm:.2f}mm"
            cv2.putText(image, dim_text, (int(x), int(y)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            measurements.append({
                "position": (int(x), int(y)),
                "dimensions": (width_mm, height_mm)
            })
    else:
        print("Error: Reference square not found!")
    
    # Display and save results
    output_path = os.path.join(os.path.dirname("./images"), "measured_output.jpg")
    cv2.imwrite(output_path, image)
    
    print(f"Measurement complete! Results saved to {output_path}")
    print("\nObjects measured:")
    for i, m in enumerate(measurements, 1):
        print(f"Object {i}: {m['dimensions'][0]:.2f}mm x {m['dimensions'][1]:.2f}mm")
    
    # Display in window (scaled if too large)
    scale = 0.7 if max(width, height) > 1000 else 1.0
    if scale < 1.0:
        display_img = cv2.resize(image, (0,0), fx=scale, fy=scale)
    else:
        display_img = image
        
    cv2.imshow("Measurement Results", display_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Use your image filename here
    image_name = "img_1.jpg"  # Change to your filename
    image_dir = "images"
    image_path = os.path.join(image_dir, image_name)
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        print("Please place your photo in the 'images' folder")
    else:
        process_image(image_path)
