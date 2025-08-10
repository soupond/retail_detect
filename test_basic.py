import cv2
from ultralytics import YOLO

# Download and use the basic YOLOv8 model
model = YOLO('yolov8n.pt')  # This will download automatically

# Test with your webcam
cap = cv2.VideoCapture(0)  # 0 = default camera

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run detection
    results = model(frame)
    
    # Draw results on frame
    annotated_frame = results[0].plot()
    
    # Show the frame
    cv2.imshow('Basic Detection Test', annotated_frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()