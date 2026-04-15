compatible with Python version 3.10 
1.Create a virtual env
   1. python -m venv venv
   2. venv\Scripts\activate

2.Install all the dependencies 
 1. pip install opencv-python==4.8.1.78
 2. pip install numpy==1.24.3
 3. pip install tensorflow==2.13.0
 4. pip install tf-keras
 5. pip install protobuf==3.20.3
 6. pip install deepface==0.0.79
 7. pip install scikit-learn==1.3.2
 8. pip install mediapipe==0.10.9

3.Verify if everything is installed
python -c "import cv2; import tensorflow as tf; import deepface; import mediapipe; import sklearn; print('ALL OK')"

4. Run:
   1. python train_model.py
   2. python gender_detection.py
