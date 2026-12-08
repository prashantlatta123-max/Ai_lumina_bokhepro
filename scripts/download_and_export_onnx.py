"""
Lumina Bokeh Pro — High-Precision Offline ONNX Model Exporter
Run this script in Google Colab (Free GPU) or on your PC to export maximum-precision
FP16/FP32 ONNX models for Depth Anything V2, EdgeSAM, ViTMatte-S, and BiRefNet.

Output files go into: app/src/main/assets/models/ (or import directly inside the Android app)
"""

import os
import torch

OUT_DIR = "exported_onnx_models"
os.makedirs(OUT_DIR, exist_ok=True)


def export_depth_anything_v2(model_id="depth-anything/Depth-Anything-V2-Base-hf"):
    from transformers import AutoModelForDepthEstimation
    print(f"Loading {model_id}...")
    model = AutoModelForDepthEstimation.from_pretrained(model_id).eval()
    dummy = torch.randn(1, 3, 518, 518)
    out_path = os.path.join(OUT_DIR, "depth_anything_v2.onnx")
    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["pixel_values"],
        output_names=["predicted_depth"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported: {out_path}")


def export_vitmatte_small(model_id="hustvl/vitmatte-small-composition-1k"):
    from transformers import VitMatteForImageMatting
    print(f"Loading {model_id}...")
    model = VitMatteForImageMatting.from_pretrained(model_id).eval()
    dummy = torch.randn(1, 4, 512, 512)  # 3 RGB + 1 Auto-Trimap channel
    out_path = os.path.join(OUT_DIR, "vitmatte_s.onnx")
    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["pixel_values"],
        output_names=["alphas"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported: {out_path}")


def export_birefnet(model_id="ZhengPeng7/BiRefNet"):
    from transformers import AutoModelForImageSegmentation
    print(f"Loading {model_id}...")
    model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True).eval()
    dummy = torch.randn(1, 3, 1024, 1024)
    out_path = os.path.join(OUT_DIR, "birefnet.onnx")
    torch.onnx.export(
        model,
        dummy,
        out_path,
        input_names=["pixel_values"],
        output_names=["mask"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported: {out_path}")


if __name__ == "__main__":
    print("Install dependencies first: pip install torch transformers onnx onnxruntime")
    print("Uncomment the models you want to export below:")
    # export_depth_anything_v2("depth-anything/Depth-Anything-V2-Large-hf")
    # export_vitmatte_small()
    # export_birefnet()
    print("For EdgeSAM encoder/decoder ONNX, download official weights from chongzhou96/EdgeSAM releases.")
