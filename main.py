import cv2
import numpy as np
import time
import os
from flame_model import FLAME, map_mediapipe_to_flame
from face_tracker import FaceTracker
from render_animate import FaceRenderer, create_animation_video

def main():
    # Setup directories
    os.makedirs('output', exist_ok=True)
    os.makedirs('models/flame', exist_ok=True)
    
    # Initialize components
    base_path = '/home/ubuntu/FLAME_Face_Animation'
    flame_model = FLAME(os.path.join(base_path, 'models/flame/flame2020.pth'))
    face_tracker = FaceTracker(os.path.join(base_path, 'models/flame/face_landmarker.task'))
    renderer = FaceRenderer(flame_model.v_template, flame_model.faces)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam not detected. Switching to DEMO mode (character animation from image).")
        run_demo_mode(flame_model, face_tracker, renderer)
        return

    print("Webcam detected. Starting real-time tracking...")
    frames = []
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 1. MediaPipe Face Tracking
            timestamp_ms = int((time.time() - start_time) * 1000)
            face_tracker.process_frame(frame, timestamp_ms)
            blendshapes = face_tracker.get_blendshapes()
            
            # 2. Map to FLAME expression coefficients
            flame_exp = map_mediapipe_to_flame(blendshapes)
            
            # 3. Generate 3D Face Mesh
            # (In a real scenario, this would involve the actual FLAME forward pass)
            # vertices = flame_model.forward(expression=flame_exp)
            # For demo purposes, we'll simulate vertices deformation based on expression
            vertices = flame_model.v_template.clone()
            # Simulate mouth opening:
            mouth_open = flame_exp[0]
            vertices[100:200, 1] -= mouth_open * 0.1  # Shift some vertices down
            
            # 4. Render 3D Mesh
            renderer.update_mesh(vertices.numpy())
            rendered_frame = renderer.capture_frame()
            
            # Display tracking visualization
            cv2.imshow('FLAME Tracking', frame)
            cv2.imshow('3D Render', rendered_frame)
            
            frames.append(rendered_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
    # Save output
    if frames:
        create_animation_video(frames, 'output/tracking_animation.mp4')
        renderer.save_glb(vertices.numpy(), flame_model.faces, 'output/face_model.glb')

def run_demo_mode(flame_model, face_tracker, renderer):
    """
    Demo mode for when a webcam is not available.
    Animates the character with a pre-defined sequence of expressions.
    """
    print("Running Demo Animation...")
    frames = []
    
    # Simulate 60 frames of animation (2 seconds at 30fps)
    for i in range(60):
        # 1. Create oscillating expression (mouth open/close)
        mouth_open = (np.sin(i / 10.0) + 1.0) * 0.5
        blendshapes = np.zeros(52)
        blendshapes[25] = mouth_open  # mouthOpen
        
        # 2. Map to FLAME
        flame_exp = map_mediapipe_to_flame(blendshapes)
        
        # 3. Generate Mesh (Simulated)
        vertices = flame_model.v_template.clone()
        vertices[100:200, 1] -= flame_exp[0] * 0.1
        
        # 4. Render
        renderer.update_mesh(vertices.numpy())
        rendered_frame = renderer.capture_frame()
        
        frames.append(rendered_frame)
        
    # Save output
    create_animation_video(frames, 'output/demo_animation.mp4')
    renderer.save_glb(vertices.numpy(), flame_model.faces, 'output/demo_face_model.glb')
    print("Demo complete. Output saved to: output/")

if __name__ == "__main__":
    main()
