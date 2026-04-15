compatible with Python version 3.10 
1.Create a virtual env
python -m venv venv
venv\Scripts\activate

2.Install all the dependencies 
pip install opencv-python==4.8.1.78
pip install numpy==1.24.3
pip install tensorflow==2.13.0
pip install tf-keras
pip install protobuf==3.20.3
pip install deepface==0.0.79
pip install scikit-learn==1.3.2
pip install mediapipe==0.10.9

3.Verify if everything is installed
python -c "import cv2; import tensorflow as tf; import deepface; import mediapipe; import sklearn; print('ALL OK')"

4. Run:
   1. python train_model.py
   2. python gender_detection.py
