from flask import Flask, render_template, Response, jsonify
import cv2
import json
from ultralytics import YOLO
from datetime import datetime
import threading
import time

app = Flask(__name__)

# Global variables
model = YOLO('yolov8n.pt')
camera = None
detection_data = []
alerts = []
is_running = False

class VideoCamera:
    def __init__(self, camera_index=0):
        self.video = cv2.VideoCapture(camera_index)
        self.zones = {
            'entrance': (0, 0, 160, 480),
            'merchandise': (160, 0, 320, 300),  
            'checkout': (160, 300, 480, 480),
            'exit': (320, 0, 640, 480)
        }
        self.zone_colors = {
            'entrance': (0, 255, 0),
            'merchandise': (0, 255, 255),
            'checkout': (255, 255, 0),
            'exit': (255, 0, 0)
        }
        
    def __del__(self):
        self.video.release()
    
    def get_frame(self):
        global detection_data, alerts
        
        success, frame = self.video.read()
        if not success:
            return None
            
        # Run detection
        results = model(frame, verbose=False)
        current_detections = []
        current_alerts = []
        
        # Process detections
        for detection in results[0].boxes:
            if detection.conf < 0.5:
                continue
                
            cls_id = int(detection.cls)
            class_name = model.names[cls_id]
            
            if class_name == 'person':
                bbox = detection.xyxy[0].cpu().numpy()
                confidence = float(detection.conf)
                
                # Get person center
                x1, y1, x2, y2 = bbox
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                
                # Check zones
                person_zones = []
                for zone_name, (zx1, zy1, zx2, zy2) in self.zones.items():
                    if zx1 <= center_x <= zx2 and zy1 <= center_y <= zy2:
                        person_zones.append(zone_name)
                
                # Store detection
                detection_info = {
                    'timestamp': datetime.now().isoformat(),
                    'confidence': confidence,
                    'zones': person_zones,
                    'center': [center_x, center_y]
                }
                current_detections.append(detection_info)
                
                # Generate alerts
                if 'merchandise' in person_zones and len(person_zones) == 1:
                    alert = {
                        'timestamp': datetime.now().isoformat(),
                        'type': 'loitering_merchandise',
                        'description': 'Person in merchandise area',
                        'severity': 'medium',
                        'confidence': confidence
                    }
                    current_alerts.append(alert)
                
                if 'exit' in person_zones and 'checkout' not in person_zones:
                    alert = {
                        'timestamp': datetime.now().isoformat(),
                        'type': 'bypass_checkout',
                        'description': 'Person bypassing checkout',
                        'severity': 'high',
                        'confidence': confidence
                    }
                    current_alerts.append(alert)
                
                # Draw person detection
                cv2.circle(frame, (int(center_x), int(center_y)), 10, (0, 255, 0), -1)
                cv2.putText(frame, f"Person: {confidence:.2f}", 
                           (int(center_x-50), int(center_y-15)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw zones
        for zone_name, (x1, y1, x2, y2) in self.zones.items():
            color = self.zone_colors[zone_name]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, zone_name.upper(), (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw alerts on frame
        y_offset = 30
        for alert in current_alerts:
            severity_colors = {
                'low': (0, 255, 255),
                'medium': (0, 165, 255),
                'high': (0, 0, 255)
            }
            color = severity_colors.get(alert['severity'], (255, 255, 255))
            
            alert_text = f"⚠️ {alert['description']}"
            cv2.putText(frame, alert_text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y_offset += 30
        
        # Store data globally
        detection_data.extend(current_detections)
        alerts.extend(current_alerts)
        
        # Keep only recent data
        if len(detection_data) > 100:
            detection_data = detection_data[-100:]
        if len(alerts) > 50:
            alerts = alerts[-50:]
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        
        return frame

def generate_frames():
    """Generate video frames"""
    global camera, is_running
    
    while is_running:
        if camera is None:
            camera = VideoCamera(0)
        
        frame = camera.get_frame()
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.1)  # Small delay

@app.route('/')
def index():
    """Main dashboard page"""
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>🏪 Retail Theft Detection Dashboard</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 20px;
                background-color: #1e1e1e;
                color: white;
            }
            .header {
                text-align: center;
                margin-bottom: 30px;
            }
            .controls {
                display: flex;
                justify-content: center;
                gap: 10px;
                margin-bottom: 20px;
            }
            .btn {
                padding: 10px 20px;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                font-size: 16px;
            }
            .btn-start {
                background-color: #4CAF50;
                color: white;
            }
            .btn-stop {
                background-color: #f44336;
                color: white;
            }
            .btn-export {
                background-color: #2196F3;
                color: white;
            }
            .main-content {
                display: grid;
                grid-template-columns: 2fr 1fr;
                gap: 20px;
            }
            .video-section {
                background-color: #2d2d2d;
                padding: 20px;
                border-radius: 10px;
            }
            .alerts-section {
                background-color: #2d2d2d;
                padding: 20px;
                border-radius: 10px;
                max-height: 600px;
                overflow-y: auto;
            }
            .video-stream {
                width: 100%;
                border-radius: 10px;
            }
            .alert {
                padding: 10px;
                margin: 10px 0;
                border-radius: 5px;
                border-left: 4px solid;
            }
            .alert-high {
                background-color: #ffebee;
                border-color: #f44336;
                color: #c62828;
            }
            .alert-medium {
                background-color: #fff3e0;
                border-color: #ff9800;
                color: #f57c00;
            }
            .alert-low {
                background-color: #e8f5e8;
                border-color: #4caf50;
                color: #2e7d32;
            }
            .stats {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                gap: 10px;
                margin-bottom: 20px;
            }
            .stat-card {
                background-color: #3d3d3d;
                padding: 15px;
                border-radius: 8px;
                text-align: center;
            }
            .stat-number {
                font-size: 24px;
                font-weight: bold;
                color: #4CAF50;
            }
            .status {
                text-align: center;
                margin: 10px 0;
                padding: 10px;
                border-radius: 5px;
            }
            .status-running {
                background-color: #4CAF50;
                color: white;
            }
            .status-stopped {
                background-color: #f44336;
                color: white;
            }
        </style>
        <script>
            let statusInterval;
            
            function startDetection() {
                fetch('/start')
                    .then(response => response.json())
                    .then(data => {
                        updateStatus();
                        document.getElementById('video-stream').src = '/video_feed';
                    });
            }
            
            function stopDetection() {
                fetch('/stop')
                    .then(response => response.json())
                    .then(data => {
                        updateStatus();
                        document.getElementById('video-stream').src = '';
                    });
            }
            
            function updateStatus() {
                fetch('/status')
                    .then(response => response.json())
                    .then(data => {
                        document.getElementById('status').innerHTML = 
                            `<div class="status ${data.running ? 'status-running' : 'status-stopped'}">
                                ${data.running ? '🟢 Detection Running' : '🔴 Detection Stopped'}
                            </div>`;
                        
                        document.getElementById('stats').innerHTML = `
                            <div class="stat-card">
                                <div class="stat-number">${data.total_alerts}</div>
                                <div>Total Alerts</div>
                            </div>
                            <div class="stat-card">
                                <div class="stat-number">${data.total_detections}</div>
                                <div>Total Detections</div>
                            </div>
                            <div class="stat-card">
                                <div class="stat-number">${data.high_alerts}</div>
                                <div>High Priority</div>
                            </div>
                        `;
                        
                        // Update alerts
                        let alertsHtml = '<h3>🚨 Recent Alerts</h3>';
                        data.recent_alerts.forEach(alert => {
                            alertsHtml += `
                                <div class="alert alert-${alert.severity}">
                                    <strong>${alert.description}</strong><br>
                                    <small>🕒 ${new Date(alert.timestamp).toLocaleTimeString()} | 
                                    🎯 ${alert.confidence.toFixed(2)}</small>
                                </div>
                            `;
                        });
                        document.getElementById('alerts').innerHTML = alertsHtml;
                    });
            }
            
            function exportData() {
                window.open('/export', '_blank');
            }
            
            // Update status every 2 seconds
            setInterval(updateStatus, 2000);
            updateStatus(); // Initial load
        </script>
    </head>
    <body>
        <div class="header">
            <h1>🏪 Retail Theft Detection Dashboard</h1>
        </div>
        
        <div class="controls">
            <button class="btn btn-start" onclick="startDetection()">▶️ Start Detection</button>
            <button class="btn btn-stop" onclick="stopDetection()">⏹️ Stop Detection</button>
            <button class="btn btn-export" onclick="exportData()">📥 Export Data</button>
        </div>
        
        <div id="status"></div>
        
        <div class="stats" id="stats"></div>
        
        <div class="main-content">
            <div class="video-section">
                <h3>📹 Live Camera Feed</h3>
                <img id="video-stream" class="video-stream" src="" alt="Video stream will appear here">
            </div>
            
            <div class="alerts-section" id="alerts">
                <h3>🚨 Recent Alerts</h3>
                <p>No alerts yet. Start detection to monitor for suspicious activity.</p>
            </div>
        </div>
    </body>
    </html>
    '''

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start')
def start_detection():
    """Start detection"""
    global is_running
    is_running = True
    return jsonify({'status': 'started'})

@app.route('/stop')
def stop_detection():
    """Stop detection"""
    global is_running, camera
    is_running = False
    if camera:
        del camera
        camera = None
    return jsonify({'status': 'stopped'})

@app.route('/status')
def get_status():
    """Get current status and data"""
    global alerts, detection_data, is_running
    
    recent_alerts = sorted(alerts, key=lambda x: x['timestamp'], reverse=True)[:10]
    high_alerts = len([a for a in alerts if a['severity'] == 'high'])
    
    return jsonify({
        'running': is_running,
        'total_alerts': len(alerts),
        'total_detections': len(detection_data),
        'high_alerts': high_alerts,
        'recent_alerts': recent_alerts
    })

@app.route('/export')
def export_data():
    """Export detection data"""
    export_data = {
        'detections': detection_data,
        'alerts': alerts,
        'export_time': datetime.now().isoformat()
    }
    
    response = app.response_class(
        response=json.dumps(export_data, indent=2),
        status=200,
        mimetype='application/json'
    )
    response.headers['Content-Disposition'] = f'attachment; filename=detection_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    
    return response

if __name__ == '__main__':
    print("🚀 Starting Retail Theft Detection Dashboard...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("🎮 Use the Start/Stop buttons to control detection")
    print("💾 Click Export Data to download results")
    
    app.run(debug=True, host='0.0.0.0', port=5000)