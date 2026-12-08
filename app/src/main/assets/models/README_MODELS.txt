Place your high-precision FP16/FP32 ONNX models here (or import them inside the app):
1. depth_anything_v2.onnx  (Depth Anything V2 Base/Large or V3 for 3D Depth Mapping)
2. edgesam_encoder.onnx    (EdgeSAM / MobileSAM Image Encoder for Tap-to-Select)
3. edgesam_decoder.onnx    (EdgeSAM / MobileSAM Prompt Decoder for <20ms Tap Detection)
4. vitmatte_s.onnx         (ViTMatte-Small for Hair-Strand Alpha Matting)
5. birefnet.onnx           (Optional: BiRefNet / BEN2 for Auto Full-Image Matting)

Run scripts/download_and_export_onnx.py (in Google Colab or PC) to generate these files automatically.
