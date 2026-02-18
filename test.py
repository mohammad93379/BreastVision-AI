import cv2
import numpy as np
import tensorflow as tf
import os

def predict_cancer(cc_image_path, mlo_image_path, model_path='output/breast_cancer_model.h5'):
    # load model
    if not os.path.exists(model_path):
        print(f"error: we cant find model in this path {model_path}")
        return None

    model = tf.keras.models.load_model(model_path)
    
    # load and pre-process the path
    def preprocess(img_path):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"erorr: we cant find the img in this path{img_path}")
        img = cv2.resize(img, (224, 224)) / 255.0
        return img

    try:
        img_cc = preprocess(cc_image_path)
        img_mlo = preprocess(mlo_image_path)
        
        # mix img
        input_data = np.stack([img_cc, img_mlo], axis=-1)
        input_data = np.expand_dims(input_data, axis=0) # اضافه کردن بعد Batch
        
        # calculating results
        predictions = model.predict(input_data)
        class_idx = np.argmax(predictions[0])
        confidence = predictions[0][class_idx] * 100
        
        classes = ['Normal/Benign-WC', 'Benign', 'Malignant']
        result = classes[class_idx]
        
        print("-" * 30)
        print(f"result: {result}")
        print(f"accuracy: {confidence:.2f}%")
        print("-" * 30)
        
        return result, confidence

    except Exception as e:
        print(f"error in image proccess: {e}")
        return None

# test
if __name__ == "__main__":
    path_cc = r"mini_cbis_ddsm_300\jpeg\1.3.6.1.4.1.9590.100.1.2.10261408111547512240423761044231037522/1-220.jpg"
    path_mlo = r"mini_cbis_ddsm_300\jpeg\1.3.6.1.4.1.9590.100.1.2.381575221712591392123051754360473574926/1-221.jpg"
    
    if os.path.exists(path_cc) and os.path.exists(path_mlo):
        predict_cancer(path_cc, path_mlo)
    else:
        print("please insert the image path correctly.")