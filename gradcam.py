# gradcam.py
# Grad-CAM implementation: produces a heatmap showing which image regions
# drove the model's prediction. Reusable module imported by app.py

import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM:
    """
    Grad-CAM: shows which parts of an image most influenced a CNN's prediction,
    by looking at how strongly the gradients flow back into the last convolutional layer.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Hooks let us "listen in" on values passing through the target layer
        # during the forward and backward pass, without modifying the model itself.
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx):
        """
        input_tensor: preprocessed image, shape (1, 3, H, W)
        class_idx: which class's prediction to explain (0 = def_front, 1 = ok_front)
        Returns: a (H, W) heatmap, values 0-1, same size as input_tensor
        """
        self.model.eval()

        # Forward pass — run the image through the model
        output = self.model(input_tensor)

        # Backward pass — compute how much the target class's score depends on
        # each activation in the target layer. This "importance" is the core of Grad-CAM.
        self.model.zero_grad()
        class_score = output[0, class_idx]
        class_score.backward()

        # Average the gradients across spatial dimensions to get one importance
        # weight per feature-map channel — channels that mattered more get higher weight
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of activation maps = the raw heatmap
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)  # we only care about features that positively support the class

        # Resize to match the input image size and normalize to 0-1
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam


def overlay_heatmap_on_image(heatmap, original_image_np, alpha=0.4):
    """
    heatmap: (H, W) array, values 0-1
    original_image_np: (H, W, 3) uint8 RGB image
    Returns: (H, W, 3) uint8 image with the heatmap overlaid
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    overlaid = np.uint8(heatmap_colored * alpha + original_image_np * (1 - alpha))
    return overlaid