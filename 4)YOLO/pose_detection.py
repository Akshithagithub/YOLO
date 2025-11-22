import cv2
from ultralytics import YOLO

# Load the YOLOv8 estimation model
model=YOLO('yolov8n-pose.pt')

# initialize the video capture object

cap=cv2.VideoCapture(r"E:\Naresh IT\data science tasks\Deep learning\car video\people_walking.mp4")

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()
    
while True:
    ret, frame=cap.read()
    if not ret:
        print("Error: could not read frame.")
        break
    
    #perform inference on he frame
    results=model(frame)
    
    # Annotate the frame
    annotated_frame=results[0].plot()
    
    # Display the annotated frame
    cv2.imshow('YOLOv8 Pose Estimation', annotated_frame)
    
    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF ==ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()