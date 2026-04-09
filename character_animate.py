import cv2
import numpy as np
import os
import torch
from character_model import RabbitFrogModel
from render_animate import FaceRenderer, create_animation_video

def main():
    # Setup directories
    os.makedirs('output', exist_ok=True)
    
    # Initialize components
    base_path = '/home/ubuntu/FLAME_Face_Animation'
    flame_model = RabbitFrogModel(os.path.join(base_path, 'models/flame/flame2020.pth'))
    renderer = FaceRenderer(flame_model.v_template, flame_model.faces)
    
    # Change mesh color to green for the character's frog hoodie
    renderer.mesh_actor.prop.color = 'limegreen'
    
    print("Generating Rabbit-Frog Emotion Animation...")
    frames = []
    
    # Sequence of emotions: Neutral -> Happy -> Surprised -> Sad -> Sleepy -> Neutral
    emotions = ["neutral", "happy", "surprised", "sad", "sleepy", "neutral"]
    
    # Generate 30 frames for each emotion transition (Total 180 frames = 6 seconds at 30fps)
    for i in range(len(emotions) - 1):
        start_emotion = emotions[i]
        end_emotion = emotions[i+1]
        
        start_params = flame_model.get_emotion_params(start_emotion)
        end_params = flame_model.get_emotion_params(end_emotion)
        
        for t in np.linspace(0, 1, 30):
            # Interpolate between emotions
            current_params = (1 - t) * start_params + t * end_params
            
            # Generate Mesh
            # (Simplified: Just apply the expression offsets)
            vertices = flame_model.v_template.clone()
            
            # Simulate expression deformation:
            # - Mouth (around indices 100-200)
            mouth_open = current_params[0, 0]
            vertices[100:200, 1] -= mouth_open * 0.15
            
            # - Eyes (around indices 3000-3500)
            eye_wide = current_params[0, 10]
            vertices[3000:3500, 1] += eye_wide * 0.05
            
            # - Brows (around indices 2000-2500)
            brow_lift = current_params[0, 2]
            vertices[2000:2500, 1] += brow_lift * 0.08
            
            # Render
            renderer.update_mesh(vertices.numpy())
            rendered_frame = renderer.capture_frame()
            
            # Add text overlay for the current emotion
            cv2.putText(rendered_frame, f"Emotion: {end_emotion.capitalize()}", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            
            frames.append(rendered_frame)
            
    # Save output
    output_video_path = 'output/rabbit_frog_emotions.mp4'
    create_animation_video(frames, output_video_path)
    
    # Export the final 3D model for the 'happy' state
    happy_params = flame_model.get_emotion_params("happy")
    happy_vertices = flame_model.v_template.clone()
    happy_vertices[100:200, 1] -= happy_params[0, 0] * 0.15
    renderer.save_glb(happy_vertices.numpy(), flame_model.faces, 'output/rabbit_frog_happy.glb')
    
    print(f"Rabbit-Frog character animation complete. Output saved to: {output_video_path}")

if __name__ == "__main__":
    main()
