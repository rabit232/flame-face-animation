import pyvista as pv
import numpy as np
import trimesh
import cv2

class FaceRenderer:
    def __init__(self, vertices=None, faces=None):
        # Enable off-screen rendering for environments without a display
        pv.start_xvfb()
        self.plotter = pv.Plotter(off_screen=True, window_size=[640, 480])
        self.plotter.background_color = 'white'
        
        # Initialize mesh (placeholder)
        if vertices is None:
            vertices = np.zeros((5023, 3))
        if faces is None:
            faces = np.zeros((9976, 3), dtype=np.int32)
            
        # Ensure vertices and faces are numpy arrays for PyVista
        if hasattr(vertices, 'numpy'):
            vertices = vertices.numpy()
            
        self.mesh = pv.PolyData(vertices, faces)
        self.mesh_actor = self.plotter.add_mesh(self.mesh, color='lightblue', show_edges=True)
        
        # Camera settings
        self.plotter.camera_position = 'xy'
        self.plotter.camera.zoom(1.5)
        self.plotter.camera.position = (0, 0, 100)
        self.plotter.camera.focal_point = (0, 0, 0)
        self.plotter.camera.up = (0, 1, 0)

    def update_mesh(self, vertices):
        """
        Update the 3D mesh vertices in real-time.
        """
        if hasattr(vertices, 'numpy'):
            vertices = vertices.numpy()
        self.mesh.points = vertices
        self.plotter.render()
        
    def capture_frame(self):
        """
        Render the 3D scene and return as an image (numpy array).
        """
        image = self.plotter.screenshot(None)
        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image_bgr

    def save_glb(self, vertices, faces, path='output/face.glb'):
        """
        Save the 3D model as a GLB file.
        """
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        mesh.export(path)
        print(f"3D model saved to: {path}")

def create_animation_video(frames, path='output/animation.mp4', fps=30):
    """
    Save a list of rendered frames as an MP4 video.
    """
    if not frames:
        return
    height, width, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, (width, height))
    
    for frame in frames:
        out.write(frame)
        
    out.release()
    print(f"Animation video saved to: {path}")
