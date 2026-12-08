package com.sarotech.luminabokeh.io

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import com.sarotech.luminabokeh.model.LoadedPhoto
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.max

object ImageLoader {

    private val PRESERVED_EXIF_TAGS = listOf(
        ExifInterface.TAG_MAKE,
        ExifInterface.TAG_MODEL,
        ExifInterface.TAG_DATETIME,
        ExifInterface.TAG_DATETIME_ORIGINAL,
        ExifInterface.TAG_EXPOSURE_TIME,
        ExifInterface.TAG_F_NUMBER,
        ExifInterface.TAG_ISO_SPEED_RATINGS,
        ExifInterface.TAG_FOCAL_LENGTH,
        ExifInterface.TAG_GPS_LATITUDE,
        ExifInterface.TAG_GPS_LONGITUDE,
        ExifInterface.TAG_GPS_LATITUDE_REF,
        ExifInterface.TAG_GPS_LONGITUDE_REF,
        ExifInterface.TAG_WHITE_BALANCE
    )

    suspend fun loadForEditing(context: Context, uri: Uri, previewMaxDim: Int = 1080): LoadedPhoto =
        withContext(Dispatchers.IO) {
            val exifMap = mutableMapOf<String, String>()
            var orientation = ExifInterface.ORIENTATION_NORMAL

            context.contentResolver.openInputStream(uri)?.use { stream ->
                val exif = ExifInterface(stream)
                orientation = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
                for (tag in PRESERVED_EXIF_TAGS) {
                    exif.getAttribute(tag)?.let { exifMap[tag] = it }
                }
            }

            val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, boundsOpts)
            }
            val rawW = boundsOpts.outWidth.coerceAtLeast(1)
            val rawH = boundsOpts.outHeight.coerceAtLeast(1)
            val rotated90 = orientation == ExifInterface.ORIENTATION_ROTATE_90 ||
                orientation == ExifInterface.ORIENTATION_ROTATE_270
            val origW = if (rotated90) rawH else rawW
            val origH = if (rotated90) rawW else rawH

            val maxSide = max(rawW, rawH)
            var sampleSize = 1
            while (maxSide / (sampleSize * 2) >= previewMaxDim) {
                sampleSize *= 2
            }
            val previewOpts = BitmapFactory.Options().apply {
                inScaled = false
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val decoded = context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, previewOpts)
            } ?: throw IllegalStateException("Unable to decode image from URI")

            val upright = applyExifOrientation(decoded, orientation)
            val preview = scaleDownIfNeeded(upright, previewMaxDim)

            LoadedPhoto(
                uri = uri,
                originalWidth = origW,
                originalHeight = origH,
                previewBitmap = preview,
                exifTags = exifMap
            )
        }

    suspend fun loadFullOriginal(context: Context, uri: Uri, extraRotationDeg: Int = 0): Bitmap =
        withContext(Dispatchers.IO) {
            var orientation = ExifInterface.ORIENTATION_NORMAL
            context.contentResolver.openInputStream(uri)?.use { stream ->
                val exif = ExifInterface(stream)
                orientation = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            }

            val fullOpts = BitmapFactory.Options().apply {
                inScaled = false
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val fullBmp = context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, fullOpts)
            } ?: throw IllegalStateException("Unable to decode full-resolution image")

            val upright = applyExifOrientation(fullBmp, orientation)
            if (extraRotationDeg % 360 == 0) {
                upright
            } else {
                val matrix = Matrix().apply { postRotate(extraRotationDeg.toFloat()) }
                val rotated = Bitmap.createBitmap(upright, 0, 0, upright.width, upright.height, matrix, true)
                if (rotated !== upright) upright.recycle()
                rotated
            }
        }

    private fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            else -> return bitmap
        }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }

    private fun scaleDownIfNeeded(bitmap: Bitmap, maxDim: Int): Bitmap {
        val maxSide = max(bitmap.width, bitmap.height)
        if (maxSide <= maxDim) return bitmap
        val ratio = maxDim.toFloat() / maxSide.toFloat()
        val dstW = (bitmap.width * ratio).toInt().coerceAtLeast(1)
        val dstH = (bitmap.height * ratio).toInt().coerceAtLeast(1)
        val scaled = Bitmap.createScaledBitmap(bitmap, dstW, dstH, true)
        if (scaled !== bitmap) bitmap.recycle()
        return scaled
    }
}
