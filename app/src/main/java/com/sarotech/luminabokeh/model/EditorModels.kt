package com.sarotech.luminabokeh.model

import android.graphics.Bitmap
import android.net.Uri

enum class BokehShape(val id: Int, val label: String) {
    CIRCLE(0, "Circle"),
    HEXAGON(1, "Hexagon"),
    TRIANGLE(2, "Triangle"),
    OVAL(3, "Anamorphic"),
    SWIRL(4, "Swirly")
}

enum class LensStyle(
    val id: Int,
    val title: String,
    val subtitle: String,
    val defaultShape: BokehShape,
    val defaultSwirl: Float,
    val defaultGlow: Float,
    val defaultFalloff: Float,
    val flareEnabled: Boolean = false
) {
    BIOTAR(0, "ZEISS Biotar", "50mm Swirly", BokehShape.SWIRL, 0.85f, 0.65f, 1.0f),
    SONNAR(1, "ZEISS Sonnar", "85mm Creamy", BokehShape.CIRCLE, 0.0f, 0.45f, 1.35f),
    PLANAR(2, "ZEISS Planar", "50mm Classic", BokehShape.CIRCLE, 0.10f, 0.70f, 1.0f),
    DISTAGON(3, "ZEISS Distagon", "35mm Hexagon", BokehShape.HEXAGON, 0.0f, 0.75f, 0.95f),
    B_SPEED(4, "ZEISS B-Speed", "35mm Triangle", BokehShape.TRIANGLE, 0.0f, 0.80f, 0.95f),
    CINEMATIC(5, "Cinematic", "Anamorphic Oval", BokehShape.OVAL, 0.15f, 0.75f, 1.1f),
    CINE_FLARE(6, "Cine-Flare", "Anamorphic + Flare", BokehShape.OVAL, 0.15f, 0.85f, 1.05f, flareEnabled = true),
    CLASSIC_DSLR(7, "DSLR 85mm", "Optical Smooth", BokehShape.CIRCLE, 0.0f, 0.55f, 1.15f)
}

enum class ExportFormat(val label: String, val ext: String, val mimeType: String, val description: String) {
    JPG_100("JPG Master", "jpg", "image/jpeg", "100% Quality • Original EXIF Preserved"),
    PNG_LOSSLESS("PNG Lossless", "png", "image/png", "Zero Compression • Pixel-Perfect"),
    DNG_16BIT("DNG 16-bit", "dng", "image/x-adobe-dng", "16-bit Linear DNG • Pro RAW Workflow")
}

data class EditParams(
    val lensStyle: LensStyle = LensStyle.BIOTAR,
    val bokehShape: BokehShape = BokehShape.SWIRL,
    val apertureFStop: Float = 1.4f,      // f/0.95 (strongest) to f/16.0 (sharpest)
    val highlightGlow: Float = 0.65f,     // 0.0 to 1.0
    val swirlIntensity: Float = 0.85f,    // 0.0 to 1.0
    val depthFalloff: Float = 1.0f,       // 0.3 to 2.2
    val grainMatch: Float = 0.25f,        // 0.0 to 1.0 (optical sensor noise matching)
    val cineFlare: Float = 0.0f,          // 0.0 to 1.0
    val focusX: Float = 0.5f,             // normalized [0..1]
    val focusY: Float = 0.5f,             // normalized [0..1]
    val focusDepth: Float = 0.85f,        // locked depth plane [0..1], 1.0 = closest
    val exposure: Float = 0.0f,           // -2.0 to +2.0 EV
    val contrast: Float = 0.0f,           // -1.0 to +1.0
    val highlights: Float = 0.0f,         // -1.0 to +1.0
    val shadows: Float = 0.0f,            // -1.0 to +1.0
    val warmth: Float = 0.0f,             // -1.0 to +1.0
    val tint: Float = 0.0f,               // -1.0 to +1.0
    val rotationDegrees: Int = 0          // 0, 90, 180, 270
) {
    fun blurStrengthNormalized(): Float {
        // Map f/0.95 -> 1.0, f/16.0 -> 0.0 using optical inverse-aperture curve
        val clamped = apertureFStop.coerceIn(0.95f, 16.0f)
        val inv = (1.0f / clamped - 1.0f / 16.0f) / (1.0f / 0.95f - 1.0f / 16.0f)
        return inv.coerceIn(0.0f, 1.0f)
    }
}

data class LoadedPhoto(
    val uri: Uri,
    val originalWidth: Int,
    val originalHeight: Int,
    val previewBitmap: Bitmap,
    val exifTags: Map<String, String>
)

data class AiMaps(
    val width: Int,
    val height: Int,
    val depthMap: FloatArray,         // [0..1], higher = closer to camera
    val alphaMatte: FloatArray,       // [0..1], 1.0 = sharp foreground subject
    val inpaintedBgBitmap: Bitmap,    // edge-inpainted background layer (eliminates halo)
    val detectedMode: String,         // "AI Precision (Depth+SAM+Matte)" or "Optical Fallback"
    val lockedFocusDepth: Float
)

data class ModelAvailability(
    val hasDepthModel: Boolean,
    val hasSamEncoder: Boolean,
    val hasSamDecoder: Boolean,
    val hasVitMatte: Boolean,
    val hasBiRefNet: Boolean
) {
    val isFullAiReady: Boolean
        get() = hasDepthModel && (hasBiRefNet || (hasSamEncoder && hasSamDecoder))

    val installedCount: Int
        get() = listOf(hasDepthModel, hasSamEncoder, hasSamDecoder, hasVitMatte, hasBiRefNet).count { it }
}
