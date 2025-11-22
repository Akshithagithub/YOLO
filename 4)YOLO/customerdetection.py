import cv2
from ultralytics import YOLO

model=YOLO("yolov8n.pt")

#Initialise the video capture object
cap=cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not oprn video stream.")
    exit()
    
while True:
    ret,frame=cap.read()
    if not ret:
        print("Error: Could not read frame")
        break
    
    #perform inference on the frame
    results=model(frame)
    annotated_frame=results[0].plot()
    
    #Display the annotated frame
    cv2.imshow('YOLOv8 customer Detection', annotated_frame)
    
    #Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()