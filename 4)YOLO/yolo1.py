import ultralytics
ultralytics.checks()

from ultralytics  import YOLO
import numpy
#LOad a pretrained yolov11 model
model=YOLO("yolo11n.pt","v11")

detection_output=model.predict(source=r"C:\Users\akshi\Downloads\download (1).jpeg",conf=0.25,save=True)

print(detection_output)
