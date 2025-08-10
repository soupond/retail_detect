import cv2
from ultralytics import YOLO
import time
import os

print("🚀 Starting Retail Theft Detection System...")

# Initialize the model and camera
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)  # Use camera 0 as confirmed working

# Create output folder
os.makedirs('detection_results', exist_ok=True)

# Define zones (customize these based on your camera view)
zones = {
    'entrance': (0, 0, 200, 480),
    'merchandise': (200, 0, 440, 300),  
    'checkout': (200, 300, 440, 480),
    'exit': (440, 0, 640, 480)
}

# Track people and suspicious behavior
person_tracks = {}
alerts = []

def draw_zones(frame):
    """Draw store zones on frame"""
    for zone_name, (x1, y1, x2, y2) in zones.items():
        color = (0, 255, 255) if zone_name == 'merchandise' else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, zone_name.upper(), (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame

def is_in_zone(bbox, zone):
    """Check if person center is in zone"""
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    zone_x1, zone_y1, zone_x2, zone_y2 = zone
    return zone_x1 <= center_x <= zone_x2 and zone_y1 <= center_y <= zone_y2

def analyze_behavior(detections, frame_count):
    """Analyze for suspicious behavior"""
    current_alerts = []
    
    for detection in detections.boxes:
        if detection.conf < 0.5:  # Skip low confidence
            continue
            
        cls_id = int(detection.cls)
        class_name = model.names[cls_id]
        
        if class_name == 'person':
            bbox = detection.xyxy[0].cpu().numpy()
            confidence = float(detection.conf)
            
            # Check which zones person is in
            current_zones = []
            for zone_name, zone_coords in zones.items():
                if is_in_zone(bbox, zone_coords):
                    current_zones.append(zone_name)
            
            # Simple suspicious behavior detection
            if 'merchandise' in current_zones and len(current_zones) == 1:
                # Person only in merchandise area
                current_alerts.append({
                    'type': 'loitering_merchandise',
                    'description': 'Person in merchandise area',
                    'severity': 'medium',
                    'zones': current_zones,
                    'confidence': confidence
                })
            
            if 'exit' in current_zones and 'checkout' not in current_zones:
                # Person at exit without going through checkout
                current_alerts.append({
                    'type': 'bypass_checkout',
                    'description': 'Person bypassing checkout',
                    'severity': 'high',
                    'zones': current_zones,
                    'confidence': confidence
                })
    
    return current_alerts

def draw_detections_and_alerts(frame, detections, frame_alerts):
    """Draw detection boxes and alerts"""
    # Draw zones first
    frame = draw_zones(frame)
    
    # Draw person detections
    for detection in detections.boxes:
        if detection.conf < 0.5:
            continue
            
        cls_id = int(detection.cls)
        class_name = model.names[cls_id]
        
        if class_name == 'person':
            bbox = detection.xyxy[0].cpu().numpy()
            confidence = float(detection.conf)
            
            # Draw bounding box
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), 
                         (int(bbox[2]), int(bbox[3])), (0, 255, 0), 2)
            
            # Draw label
            label = f"Person: {confidence:.2f}"
            cv2.putText(frame, label, (int(bbox[0]), int(bbox[1])-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Draw alerts
    y_offset = 30
    for alert in frame_alerts:
        severity_colors = {
            'low': (0, 255, 255),     # Yellow
            'medium': (0, 165, 255),  # Orange  
            'high': (0, 0, 255)       # Red
        }
        color = severity_colors.get(alert['severity'], (255, 255, 255))
        
        alert_text = f"⚠️ {alert['description']}"
        cv2.putText(frame, alert_text, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y_offset += 30
    
    # Draw status info
    cv2.putText(frame, f"Alerts: {len(frame_alerts)}", (10, frame.shape[0]-40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "Press 'q' to quit, 's' to save screenshot", (10, frame.shape[0]-15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame

print("📹 Camera initialized. Starting detection...")
print("🏪 Store zones defined:")
print("   - Green boxes: Entrance, Checkout, Exit")  
print("   - Yellow box: Merchandise area (watch for suspicious activity)")
print("⚠️  Alerts will appear when suspicious behavior detected")
print("💾 Press 's' to save screenshot, 'q' to quit")

frame_count = 0
screenshot_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Could not read frame from camera")
        break
    
    # Run YOLO detection
    results = model(frame, verbose=False)  # verbose=False to reduce output
    
    # Analyze behavior
    frame_alerts = analyze_behavior(results[0], frame_count)
    alerts.extend(frame_alerts)
    
    # Draw everything on frame
    display_frame = draw_detections_and_alerts(frame, results[0], frame_alerts)
    
    # Show the frame
    cv2.imshow('🏪 Retail Theft Detection System', display_frame)
    
    # Handle keyboard input
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Save screenshot
        screenshot_count += 1
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        screenshot_path = f'detection_results/screenshot_{timestamp}_{screenshot_count}.jpg'
        cv2.imwrite(screenshot_path, display_frame)
        print(f"📸 Screenshot saved: {screenshot_path}")
    
    frame_count += 1

# Cleanup and summary
cap.release()
cv2.destroyAllWindows()

# Save detection summary
if alerts:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_path = f'detection_results/detection_report_{timestamp}.txt'
    
    with open(report_path, 'w') as f:
        f.write("RETAIL THEFT DETECTION REPORT\n")
        f.write("="*40 + "\n")
        f.write(f"Total frames processed: {frame_count}\n")
        f.write(f"Total alerts: {len(alerts)}\n\n")
        
        # Group alerts by type
        alert_types = {}
        for alert in alerts:
            alert_type = alert['type']
            alert_types[alert_type] = alert_types.get(alert_type, 0) + 1
        
        f.write("Alert Summary:\n")
        for alert_type, count in alert_types.items():
            f.write(f"  {alert_type}: {count} occurrences\n")
        
        f.write(f"\nDetailed Alerts:\n")
        for i, alert in enumerate(alerts, 1):
            f.write(f"{i}. {alert['description']} (Severity: {alert['severity']})\n")
    
    print(f"\n📊 Detection Report saved: {report_path}")

print(f"\n✅ Detection session completed!")
print(f"📊 Total frames processed: {frame_count}")
print(f"⚠️  Total alerts generated: {len(alerts)}")
print(f"📸 Screenshots saved: {screenshot_count}")

if alerts:
    print(f"\n🚨 Alert Summary:")
    alert_types = {}
    for alert in alerts:
        alert_type = alert['type']
        alert_types[alert_type] = alert_types.get(alert_type, 0) + 1
    
    for alert_type, count in alert_types.items():
        print(f"   {alert_type}: {count} times")
else:
    print("✅ No suspicious activity detected!")