package com.sarotech.luminabokeh.ai

import android.content.Context
import android.net.Uri
import com.sarotech.luminabokeh.model.ModelAvailability
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

object ModelRegistry {
    const val DEPTH_MODEL = "depth_anything_v2.onnx"
    const val SAM_ENCODER = "edgesam_encoder.onnx"
    const val SAM_DECODER = "edgesam_decoder.onnx"
    const val VITMATTE_MODEL = "vitmatte_s.onnx"
    const val BIREFNET_MODEL = "birefnet.onnx"

    private fun modelsDir(context: Context): File {
        val dir = File(context.filesDir, "models")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    /**
     * Resolves an ONNX model file by checking:
     * 1. Internal app storage (imported by user)
     * 2. Bundled APK assets/models/ (copied once to internal storage for mmap ONNX access)
     */
    fun resolveModelFile(context: Context, fileName: String): File? {
        val localFile = File(modelsDir(context), fileName)
        if (localFile.exists() && localFile.length() > 1024L) {
            return localFile
        }
        return try {
            val assetList = context.assets.list("models") ?: emptyArray()
            if (assetList.contains(fileName)) {
                context.assets.open("models/$fileName").use { input ->
                    FileOutputStream(localFile).use { output ->
                        input.copyTo(output, bufferSize = 65536)
                    }
                }
                if (localFile.exists() && localFile.length() > 1024L) localFile else null
            } else {
                null
            }
        } catch (_: Exception) {
            null
        }
    }

    fun checkAvailability(context: Context): ModelAvailability {
        return ModelAvailability(
            hasDepthModel = resolveModelFile(context, DEPTH_MODEL) != null,
            hasSamEncoder = resolveModelFile(context, SAM_ENCODER) != null,
            hasSamDecoder = resolveModelFile(context, SAM_DECODER) != null,
            hasVitMatte = resolveModelFile(context, VITMATTE_MODEL) != null,
            hasBiRefNet = resolveModelFile(context, BIREFNET_MODEL) != null
        )
    }

    /**
     * Imports a user-selected .onnx file from phone storage into the app's offline model directory.
     */
    suspend fun importModelFromUri(
        context: Context,
        uri: Uri,
        targetFileName: String
    ): Boolean = withContext(Dispatchers.IO) {
        try {
            val dest = File(modelsDir(context), targetFileName)
            val temp = File(modelsDir(context), "$targetFileName.tmp")
            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(temp).use { output ->
                    input.copyTo(output, bufferSize = 131072)
                }
            } ?: return@withContext false

            if (temp.length() > 1024L) {
                if (dest.exists()) dest.delete()
                temp.renameTo(dest)
                true
            } else {
                temp.delete()
                false
            }
        } catch (_: Exception) {
            false
        }
    }
}
