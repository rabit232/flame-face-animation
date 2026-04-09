import cv2
import mediapipe as mp
import numpy as np

class FaceTracker:
    def __init__(self, model_path='models/flame/face_landmarker.task'):
        # Use the tasks API which is the modern way in MediaPipe
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        # Configure MediaPipe
        self.options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1
        )
        self.landmarker = FaceLandmarker.create_from_options(self.options)
        self.blendshapes = np.zeros(52)
        self.transformation_matrix = np.eye(4)

    def process_frame(self, frame, timestamp_ms):
        """
        Process a single video frame and extract blendshapes and pose.
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect face landmarks
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        
        if result.face_blendshapes:
            # MediaPipe 52 blendshapes:
            # 0: _neutral, 1: browDownLeft, 2: browDownRight, ...
            # Each result contains 'category_name' and 'score'
            self.blendshapes = np.array([b.score for b in result.face_blendshapes[0]])
            
        if result.facial_transformation_matrixes:
            self.transformation_matrix = result.facial_transformation_matrixes[0]
            
        return result

    def get_blendshapes(self):
        return self.blendshapes

    def get_head_pose(self):
        """
        Extract rotation (Euler angles) and translation from transformation matrix.
        """
        # Transformation matrix is 4x4:
        # [ R | T ]
        # [ 0 | 1 ]
        rotation_matrix = self.transformation_matrix[:3, :3]
        translation = self.transformation_matrix[:3, 3]
        
        # Convert rotation matrix to Euler angles (yaw, pitch, roll)
        sy = np.sqrt(rotation_matrix[0,0] * rotation_matrix[0,0] +  rotation_matrix[1,0] * rotation_matrix[1,0])
        singular = sy < 1e-6
        if not singular:
            x = np.arctan2(rotation_matrix[2,1] , rotation_matrix[2,2])
            y = np.arctan2(-rotation_matrix[2,0], sy)
            z = np.arctan2(rotation_matrix[1,0], rotation_matrix[0,0])
        else:
            x = np.arctan2(-rotation_matrix[1,2], rotation_matrix[1,1])
            y = np.arctan2(-rotation_matrix[2,0], sy)
            z = 0
            
        return np.array([x, y, z]), translation
