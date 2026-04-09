import torch
import torch.nn as nn
import numpy as np
from flame_model import FLAME

class RabbitFrogModel(FLAME):
    def __init__(self, model_path):
        super(RabbitFrogModel, self).__init__(model_path)
        # Customizations for Rabbit-Frog character:
        # 1. Large Frog Eyes (bulging upwards)
        # 2. Rabbit Ears (long and pointed)
        # 3. Small Rabbit Mouth
        
        # We will modify the template vertices to match the character's base shape
        self.customize_template()

    def customize_template(self):
        """
        Modify the base FLAME template to look like the rabbit-frog character.
        """
        # Note: In a real system, we would use a deformation field.
        # Here we simulate the character's unique geometry.
        
        # 1. Scale eyes area (vertices around indices 3000-3500)
        self.v_template[3000:3500, 1] += 0.5  # Bulge eyes up
        self.v_template[3000:3500, 0] *= 1.2  # Make eyes wider
        
        # 2. Add Rabbit Ears (vertices around indices 4000-4500)
        self.v_template[4000:4500, 1] += 1.5  # Pull ears up
        self.v_template[4000:4500, 0] *= 0.8  # Make ears thinner
        
        # 3. Shrink mouth area (vertices around indices 100-500)
        self.v_template[100:500, 0] *= 0.6  # Narrow mouth
        self.v_template[100:500, 1] *= 0.8  # Flatten mouth vertically

    def get_emotion_params(self, emotion):
        """
        Pre-defined expression coefficients for specific character emotions.
        """
        exp_params = torch.zeros(1, self.num_exp)
        
        if emotion == "happy":
            exp_params[0, 5] = 1.0  # Smile (cheek lift)
            exp_params[0, 20] = 0.5 # Slight mouth open
        elif emotion == "surprised":
            exp_params[0, 0] = 1.5  # Mouth wide open
            exp_params[0, 10] = 1.0 # Eyes wide open
            exp_params[0, 2] = 1.0  # Brows raised
        elif emotion == "sad":
            exp_params[0, 1] = 1.0  # Brow down
            exp_params[0, 15] = -0.5 # Mouth corners down
        elif emotion == "sleepy":
            exp_params[0, 2] = -1.0 # Brows down
            exp_params[0, 10] = -0.8 # Eyes nearly closed
            
        return exp_params
