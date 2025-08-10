import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

def clean_numeric(value):
    """Convert various dash characters and strings to 0, then to float"""
    if pd.isna(value) or value in ['—', '-', '–', ' ', '']:
        return 0.0
    try:
        return float(value)
    except:
        return 0.0

def main():
    # Path setup
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.normpath(os.path.join(script_dir, "..", "dataset"))
    results_path = os.path.join(root_dir, "results.csv")
    specs_path = os.path.join(root_dir, "specs.csv")
    output_path = os.path.join(root_dir, "training_data.csv")
    
    # Load data
    print(f"Loading results from: {results_path}")
    results_df = pd.read_csv(results_path)
    specs_df = pd.read_csv(specs_path)
    
    # Print column names for debugging
    print("\nColumns in results.csv:")
    print(results_df.columns.tolist())
    
    print("\nColumns in specs.csv:")
    print(specs_df.columns.tolist())
    
    # Preprocess specs
    specs_df = specs_df.rename(columns={
        'Dia (mm)': 'diameter',
        'Pitch (mm)': 'pitch',
        'Length (mm)': 'length',
        'Thick (mm)': 'thickness',
        'Head Dia (mm)': 'head_dia',
        'Side (mm)': 'side'
    })
    
    # Clean numeric columns in specs
    numeric_cols = ['diameter', 'pitch', 'length', 'thickness', 'head_dia', 'side']
    for col in numeric_cols:
        if col in specs_df.columns:
            specs_df[col] = specs_df[col].apply(clean_numeric)

    # Extract component type from image name
    def extract_component_type(name):
        name = str(name).lower()
        if 'bolt' in name:
            return 'bolt'
        elif 'nut' in name:
            return 'nut'
        elif 'screw' in name:
            return 'screw'
        return 'unknown'
    
    # Use correct measurement columns based on what's available
    if 'width_mm' in results_df.columns:
        width_col = 'width_mm'
        height_col = 'height_mm'
    elif 'measured_width' in results_df.columns:
        width_col = 'measured_width'
        height_col = 'measured_height'
    else:
        # Try to find similar columns
        width_col = [col for col in results_df.columns if 'width' in col.lower()][0]
        height_col = [col for col in results_df.columns if 'height' in col.lower()][0]
    
    print(f"\nUsing measurement columns: {width_col} and {height_col}")
    
    # Add type column
    results_df['type'] = results_df['image'].apply(extract_component_type)
    
    # Create mapping between images and specs
    def map_to_specs(row):
        img_name = str(row['image']).lower()
        
        # Try to match based on key terms
        for _, spec_row in specs_df.iterrows():
            spec_name = str(spec_row['Name']).lower()
            
            # Match M3 components
            if 'm3' in spec_name and ('m3' in img_name or '3mm' in img_name):
                return spec_row
            # Match M6 components
            elif 'm6' in spec_name and ('m6' in img_name or '6mm' in img_name):
                return spec_row
            # Match hex components
            elif 'hex' in spec_name and 'hex' in img_name:
                return spec_row
            # Match cheese head screws
            elif 'cheese' in spec_name and 'cheese' in img_name:
                return spec_row
        
        # Try partial name matching
        for _, spec_row in specs_df.iterrows():
            spec_name = str(spec_row['Name']).lower()
            if any(part in img_name for part in spec_name.split()):
                return spec_row
        
        return None
    
    # Merge results with specs
    merged_data = []
    for idx, row in results_df.iterrows():
        matched_spec = map_to_specs(row)
        if matched_spec is not None:
            merged_row = {
                'image': row['image'],
                'category': row['category'],
                'type': row['type'],
                'measured_width': row[width_col],
                'measured_height': row[height_col],
                'spec_name': matched_spec['Name'],
                'spec_type': matched_spec['Type'],
                'spec_material': matched_spec['Material'],
                'spec_diameter': clean_numeric(matched_spec['diameter']),
                'spec_pitch': clean_numeric(matched_spec['pitch']),
                'spec_length': clean_numeric(matched_spec.get('length', 0)),
                'spec_thickness': clean_numeric(matched_spec.get('thickness', 0)),
                'spec_head_dia': clean_numeric(matched_spec.get('head_dia', 0)),
                'spec_side': clean_numeric(matched_spec.get('side', 0)),
            }
            merged_data.append(merged_row)
    
    # Create DataFrame
    if not merged_data:
        print("\n❌ ERROR: No matching specs found for any images!")
        print("Check your specs.csv and image filenames for consistency.")
        return
    
    training_df = pd.DataFrame(merged_data)
    
    # Create feature columns
    training_df['width_to_height_ratio'] = training_df['measured_width'] / training_df['measured_height']
    
    # Encode categorical features
    le = LabelEncoder()
    training_df['category_encoded'] = le.fit_transform(training_df['category'])
    
    # One-hot encode types
    ohe = OneHotEncoder(sparse_output=False, drop='first')
    type_encoded = ohe.fit_transform(training_df[['type']])
    type_columns = ohe.get_feature_names_out(['type'])
    type_df = pd.DataFrame(type_encoded, columns=type_columns)
    
    # Final feature columns
    feature_columns = [
        'measured_width', 'measured_height', 'width_to_height_ratio',
        'category_encoded'
    ] + list(type_columns)
    
    # Create feature matrix
    features_df = pd.concat([
        training_df[['measured_width', 'measured_height', 'width_to_height_ratio', 'category_encoded']],
        type_df
    ], axis=1)
    
    # Create target columns
    targets_df = training_df[[
        'spec_diameter', 'spec_pitch', 'spec_length', 
        'spec_thickness', 'spec_head_dia', 'spec_side'
    ]]
    
    # Ensure all targets are numeric
    for col in targets_df.columns:
        targets_df[col] = targets_df[col].apply(clean_numeric)
    
    # Save final training data
    training_data = pd.concat([features_df, targets_df], axis=1)
    training_data.to_csv(output_path, index=False)
    
    print(f"\n✅ Training data saved to {output_path}")
    print(f"Shape: {training_data.shape}")
    print("\nFeatures:", list(features_df.columns))
    print("Targets:", list(targets_df.columns))
    
    # Show sample
    print("\nSample data:")
    print(training_data.head())
    
    # Check for non-numeric values
    print("\nChecking for non-numeric values in targets:")
    for col in targets_df.columns:
        non_numeric = training_data[col].apply(lambda x: not isinstance(x, (int, float))).sum()
        print(f"{col}: {non_numeric} non-numeric values")

if __name__ == "__main__":
    main()