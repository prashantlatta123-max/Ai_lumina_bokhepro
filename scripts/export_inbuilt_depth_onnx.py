"""
Auto-runs during GitHub Actions APK build.
Exports official Depth-Anything-V2-Small (Apache 2.0) directly into:
  app/src/main/assets/models/depth_anything_v2.onnx
so 3D Monocular Depth Mapping is 100% IN-BUILT inside the APK!
"""
import os
import torch
from transformers import AutoModelForDepthEstimation

OUT_PATH = os.path.join("app", "src", "main", "assets", "models", "depth_anything_v2.onnx")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

class DepthWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).predicted_depth

def main():
    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    print(f"Downloading & exporting {model_id} to {OUT_PATH}...")
    base_model = AutoModelForDepthEstimation.from_pretrained(model_id).eval()
    wrapped = DepthWrapper(base_model).eval()
    dummy = torch.randn(1, 3, 518, 518)

    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            dummy,
            OUT_PATH,
            input_names=["pixel_values"],
            output_names=["predicted_depth"],
            opset_version=17,
            do_constant_folding=True,
        )

    size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"SUCCESS: Bundled {OUT_PATH} ({size_mb:.1f} MB)")

if __name__ == "__main__":
    main()
