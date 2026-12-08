package com.sarotech.luminabokeh.io

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.exifinterface.media.ExifInterface
import com.sarotech.luminabokeh.gl.TiledBokehExporter
import com.sarotech.luminabokeh.model.AiMaps
import com.sarotech.luminabokeh.model.EditParams
import com.sarotech.luminabokeh.model.ExportFormat
import com.sarotech.luminabokeh.model.LoadedPhoto
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object ExportEngine {

    suspend fun exportFullResolution(
        context: Context,
        loadedPhoto: LoadedPhoto,
        aiMaps: AiMaps,
        params: EditParams,
        format: ExportFormat,
        onStatus: (String, Float) -> Unit
    ): Result<Uri> = withContext(Dispatchers.IO) {
        var fullOriginal: Bitmap? = null
        var renderedFull: Bitmap? = null
        try {
            onStatus("Loading Full Original Resolution (${loadedPhoto.originalWidth}x${loadedPhoto.originalHeight})...", 0.10f)
            fullOriginal = ImageLoader.loadFullOriginal(context, loadedPhoto.uri, params.rotationDegrees)

            onStatus("Rendering Master Optical Bokeh Tiles...", 0.25f)
            renderedFull = TiledBokehExporter.renderFullResolution(
                fullOriginal = fullOriginal,
                aiMaps = aiMaps,
                params = params,
                onProgress = { tileProg ->
                    onStatus("Rendering Optical Bokeh Tiles (${(tileProg * 100).toInt()}%)...", 0.25f + tileProg * 0.55f)
                }
            )

            fullOriginal.recycle()
            fullOriginal = null

            onStatus("Encoding ${format.label}...", 0.85f)
            val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val fileName = "LuminaBokeh_${timestamp}.${format.ext}"

            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
                put(MediaStore.MediaColumns.MIME_TYPE, format.mimeType)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/LuminaBokehPro")
                    put(MediaStore.MediaColumns.IS_PENDING, 1)
                }
            }

            val collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            } else {
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI
            }

            val outUri = context.contentResolver.insert(collection, values)
                ?: throw IllegalStateException("Failed to create MediaStore output file")

            context.contentResolver.openOutputStream(outUri)?.use { out ->
                when (format) {
                    ExportFormat.JPG_100 -> renderedFull.compress(Bitmap.CompressFormat.JPEG, 100, out)
                    ExportFormat.PNG_LOSSLESS -> renderedFull.compress(Bitmap.CompressFormat.PNG, 100, out)
                    ExportFormat.DNG_16BIT -> DngWriter.writeLinear16BitDng(renderedFull, out)
                }
            } ?: throw IllegalStateException("Failed to open output stream")

            if (format == ExportFormat.JPG_100 && loadedPhoto.exifTags.isNotEmpty()) {
                try {
                    context.contentResolver.openFileDescriptor(outUri, "rw")?.use { pfd ->
                        val exif = ExifInterface(pfd.fileDescriptor)
                        for ((tag, value) in loadedPhoto.exifTags) {
                            exif.setAttribute(tag, value)
                        }
                        exif.setAttribute(ExifInterface.TAG_SOFTWARE, "Lumina Bokeh Pro")
                        exif.saveAttributes()
                    }
                } catch (_: Throwable) {
                    // Non-fatal if device restricts EXIF rw on MediaStore descriptor
                }
            }

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val doneValues = ContentValues().apply {
                    put(MediaStore.MediaColumns.IS_PENDING, 0)
                }
                context.contentResolver.update(outUri, doneValues, null, null)
            }

            onStatus("Saved to Pictures/LuminaBokehPro/$fileName", 1.0f)
            Result.success(outUri)
        } catch (e: Throwable) {
            Result.failure(e)
        } finally {
            fullOriginal?.recycle()
            renderedFull?.recycle()
        }
    }
}
