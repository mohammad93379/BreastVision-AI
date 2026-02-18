import pandas as pd
import os
import cv2
import numpy as np

def load_and_preprocess_data(csv_path, base_image_path):
    print("loading exel...")
    df = pd.read_csv(csv_path)
    
    # delet empty space
    df.columns = df.columns.str.strip()
    
    paired_data = []
    labels = []
    
    # name of colonom in exel
    view_col = 'image view'
    pid_col = 'patient_id'
    path_col = 'image_path_in_mini'
    label_col = 'pathology'

    unique_patients = df[pid_col].unique()
    print(f"number of all patients: {len(unique_patients)}")

    for pid in unique_patients:
        patient_rows = df[df[pid_col] == pid]
        
        # found cc & mlo
        cc_row = patient_rows[patient_rows[view_col] == 'CC']
        mlo_row = patient_rows[patient_rows[view_col] == 'MLO']
        
        if not cc_row.empty and not mlo_row.empty:
            try:
                # img path
                cc_path = os.path.join(base_image_path, cc_row.iloc[0][path_col]).replace('\\', '/')
                mlo_path = os.path.join(base_image_path, mlo_row.iloc[0][path_col]).replace('\\', '/')
                
                # img read
                img_cc = cv2.imread(cc_path, cv2.IMREAD_GRAYSCALE)
                img_mlo = cv2.imread(mlo_path, cv2.IMREAD_GRAYSCALE)
                
                if img_cc is not None and img_mlo is not None:
                    # resizing of img
                    img_cc = cv2.resize(img_cc, (224, 224)) / 255.0
                    img_mlo = cv2.resize(img_mlo, (224, 224)) / 255.0
                    
                    # mix img
                    combined = np.stack([img_cc, img_mlo], axis=-1)
                    
                    # labeling
                    pathology = cc_row.iloc[0][label_col].upper()
                    if 'MALIGNANT' in pathology:
                        label = 2
                    elif 'BENIGN' in pathology:
                        label = 1
                    else:
                        label = 0 # Normal
                    
                    paired_data.append(combined)
                    labels.append(label)
            except Exception as e:
                continue
                
    print(f"number of CC/MLO match and creat: {len(paired_data)}")
    return np.array(paired_data), np.array(labels)