# Lumina Bokeh Pro — SAROTECH
**By Prashant Latta** | GitHub: https://github.com/prashantlatta123-max

## मुख्य विशेषताएं (Features)
1. **100% Offline Multi-Model AI Backend (6GB RAM Optimized):**
   - **Depth Anything V2/V3:** 3D मोनोक्युलर डेप्थ मैपिंग (Gradual DSLR Depth Falloff)
   - **EdgeSAM (Encoder + Decoder):** उंगली से किसी भी इंसान या ऑब्जेक्ट पर टैप करते ही <20ms में सटीक पहचान (Aspect-Fit Accurate Tap-to-Select)
   - **ViTMatte-S + Auto-Trimap + Fast Guided Filter:** बालों के बारीक रेशों और किनारों का परफेक्ट सेपरेशन
   - **Edge-Aware Background Inpainting:** नकली बॉर्डर (Halo / Color Bleed) को जड़ से खत्म करने का एल्गोरिदम
   - **Strict Sequential RAM Guard:** 6GB RAM (जैसे Motorola Moto G31 / Helio G85) पर बिना लैग या क्रैश के चलाने के लिए हर ONNX मॉडल काम खत्म होते ही `session.close()` + `System.gc()` करता है।

2. **Vivo ZEISS Optical Bokeh Engine (OpenGL ES 3.0 — 16-bit Linear Space):**
   - **Biotar (50mm Swirly)**, **Sonnar (85mm Creamy)**, **Planar (50mm Classic)**, **Distagon (35mm Hexagon)**, **B-Speed (35mm Triangle)**, **Cinematic (Anamorphic Oval)**, **Cine-Flare**, और **Classic DSLR 85mm**।
   - 1080p स्मूद लाइव प्रीव्यू (40 सैंपल्स — 60 FPS) और 96-सैंपल फुल-रिज़ॉल्यूशन मास्टर एक्सपोर्ट।

3. **Zero Quality Loss — Original Size Import & Tile-Cropped Master Export:**
   - हर टाइल के लिए केवल `<= 1280×1280` सब-बिटमैप GPU पर अपलोड होता है, जिससे 48MP/108MP फोटो भी कभी `GL_MAX_TEXTURE_SIZE` या VRAM क्रैश नहीं करती।
   - **JPG (100% Quality + Original EXIF)**, **PNG (Lossless)**, और **DNG (16-bit Linear DNG)**।

4. **SAROTECH Branding & About Section:**
   - कस्टम Adaptive + Legacy App Launcher Icon (`mipmap-*`) और बिल्ट-इन About डायलॉग (SAROTECH, By Prashant Latta, और क्लिकेबल GitHub लिंक)।
