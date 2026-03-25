import torch
import torch.nn.functional as F
import numpy as np
import cv2

class ExtractorState:
    """Stores activations and gradients during forward/backward passes."""
    def __init__(self):
        self.activations = None
        self.gradients = None

class GradCAM:
    """
    Grad-CAM for Explainable AI (XAI).
    Highlights regions in the input image that were important for the model's prediction.
    """
    def __init__(self, model, target_layer):
        """
        Args:
            model (nn.Module): The classification model.
            target_layer (nn.Module): The specific conv layer to extract gradients from.
        """
        self.model = model
        self.target_layer = target_layer
        self.state = ExtractorState()

        # Register hooks to save feature maps (forward) and gradients (backward)
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.state.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple; we take the first element
        self.state.gradients = grad_output[0]

    def generate_heatmap(self, input_image, target_class_idx=None):
        """
        Generates the Grad-CAM heatmaps for the batch of input frames.
        """
        # Ensure input requires grad so gradients can flow to the frozen CNN layer
        input_image = input_image.clone()
        input_image.requires_grad = True

        # 1. Forward pass
        self.model.eval()
        output = self.model(input_image)
        
        # 2. Backward pass
        self.model.zero_grad()
        output.backward(retain_graph=True)

        # 3. Get activations and gradients
        # Shape: (Batch*Seq, Channels, H_f, W_f)
        gradients = self.state.gradients 
        activations = self.state.activations 

        # Global Average Pooling of gradients to get channel weights
        # Shape: (Batch*Seq, Channels)
        weights = torch.mean(gradients, dim=(2, 3)) 

        # We perform weighted sum across channels for each image in the batch
        cam = torch.zeros(activations.shape[0], activations.shape[2], activations.shape[3], dtype=torch.float32, device=activations.device)
        for i in range(activations.shape[0]):
            for j in range(weights.shape[1]):
                cam[i] += weights[i, j] * activations[i, j]

        # Apply ReLU
        cam = F.relu(cam)
        cam = cam.cpu().detach().numpy()

        # Normalize to [0, 1] per image
        heatmaps = []
        input_h, input_w = input_image.shape[-2:]
        for i in range(cam.shape[0]):
            c = cam[i]
            c = c - np.min(c)
            # Add epsilon to avoid divide by zero
            max_val = np.max(c)
            if max_val > 0:
                c = c / max_val
            c = cv2.resize(c, (input_w, input_h))
            heatmaps.append(c)

        return np.array(heatmaps)

def overlay_heatmap(original_image, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlays a heatmap on an original image for visualization.
    Args:
        original_image (np.ndarray): Original image array (H, W, 3) in RGB format.
        heatmap (np.ndarray): 2D heatmap array (H, W) values 0 to 1.
    """
    # Convert heatmap to 8-bit image
    heatmap_colored = np.uint8(255 * heatmap)
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(heatmap_colored, colormap)
    
    # Convert from BGR (OpenCV default) to RGB to match original image
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Ensure original_image is uint8
    if original_image.dtype != np.uint8:
        if original_image.max() <= 1.0:
            original_image = np.uint8(255 * original_image)
        else:
            original_image = original_image.astype(np.uint8)

    # Blend
    superimposed_img = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
    
    return superimposed_img
