import cv2
import time

print("Testing camera access...")

# Test different camera indices
for camera_index in range(5):  # Test cameras 0, 1, 2, 3, 4
    print(f"\nTrying camera index {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    
    if cap.isOpened():
        print(f"✅ Camera {camera_index} is available!")
        
        # Try to read a frame
        ret, frame = cap.read()
        if ret:
            print(f"✅ Successfully read frame from camera {camera_index}")
            print(f"   Frame size: {frame.shape}")
            
            # Show the frame for 3 seconds
            cv2.imshow(f'Camera {camera_index} Test', frame)
            print(f"📺 Showing camera {camera_index} window for 3 seconds...")
            cv2.waitKey(3000)  # Wait 3 seconds
            cv2.destroyAllWindows()
            
            # Ask user if they saw the window
            response = input(f"Did you see the camera window for camera {camera_index}? (y/n): ")
            if response.lower() == 'y':
                print(f"🎉 Great! Use camera index {camera_index} in your code")
                cap.release()
                break
        else:
            print(f"❌ Camera {camera_index} exists but can't read frames")
        
        cap.release()
    else:
        print(f"❌ Camera {camera_index} not available")

print("\n" + "="*50)
print("Camera test completed!")
print("\nIf you saw a camera window:")
print("- Note which camera index worked")
print("- Use that index in your detection code")
print("\nIf no camera window appeared:")
print("- Check camera permissions")
print("- Make sure your camera isn't being used by another app")
print("- Try running as administrator")