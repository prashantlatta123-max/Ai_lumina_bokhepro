package com.sarotech.luminabokeh.ai

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.min

/**
 * Pure Kotlin O(N) Fast Guided Image Filter (He et al., 2015).
 * Locks low-resolution AI depth maps and alpha mattes tightly to the exact pixel edges
 * of the high-resolution RGB guide image with zero external native library dependencies.
 */
object FastGuidedFilter {

    fun filterGrayscaleGuide(
        guideBitmap: Bitmap,
        srcMap: FloatArray,
        radius: Int = 8,
        eps: Float = 1e-4f
    ): FloatArray {
        val w = guideBitmap.width
        val h = guideBitmap.height
        val n = w * h
        require(srcMap.size == n) { "srcMap size must match guideBitmap dimensions ($w x $h)" }

        val pixels = IntArray(n)
        guideBitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        // Compute luminance guide I in [0..1]
        val guide = FloatArray(n)
        for (i in 0 until n) {
            val c = pixels[i]
            val r = ((c shr 16) and 0xFF) * (1f / 255f)
            val g = ((c shr 8) and 0xFF) * (1f / 255f)
            val b = (c and 0xFF) * (1f / 255f)
            guide[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }

        val meanI = boxFilter(guide, w, h, radius)
        val meanP = boxFilter(srcMap, w, h, radius)

        val ii = FloatArray(n) { guide[it] * guide[it] }
        val ip = FloatArray(n) { guide[it] * srcMap[it] }

        val corrI = boxFilter(ii, w, h, radius)
        val corrIP = boxFilter(ip, w, h, radius)

        val a = FloatArray(n)
        val b = FloatArray(n)
        for (i in 0 until n) {
            val varI = max(0f, corrI[i] - meanI[i] * meanI[i])
            val covIP = corrIP[i] - meanI[i] * meanP[i]
            val ai = covIP / (varI + eps)
            a[i] = ai
            b[i] = meanP[i] - ai * meanI[i]
        }

        val meanA = boxFilter(a, w, h, radius)
        val meanB = boxFilter(b, w, h, radius)

        return FloatArray(n) { i ->
            (meanA[i] * guide[i] + meanB[i]).coerceIn(0f, 1f)
        }
    }

    /**
     * Separable O(N) Box Filter using running prefix sums.
     */
    private fun boxFilter(src: FloatArray, w: Int, h: Int, r: Int): FloatArray {
        val temp = FloatArray(w * h)
        val dst = FloatArray(w * h)

        // Horizontal pass
        for (y in 0 until h) {
            val row = y * w
            var sum = 0f
            val firstRight = min(w - 1, r)
            for (x in 0..firstRight) sum += src[row + x]

            for (x in 0 until w) {
                val left = max(0, x - r)
                val right = min(w - 1, x + r)
                val count = (right - left + 1).toFloat()
                temp[row + x] = sum / count

                val nextAdd = x + r + 1
                if (nextAdd < w) sum += src[row + nextAdd]
                val nextSub = x - r
                if (nextSub >= 0) sum -= src[row + nextSub]
            }
        }

        // Vertical pass
        for (x in 0 until w) {
            var sum = 0f
            val firstBottom = min(h - 1, r)
            for (y in 0..firstBottom) sum += temp[y * w + x]

            for (y in 0 until h) {
                val top = max(0, y - r)
                val bottom = min(h - 1, y + r)
                val count = (bottom - top + 1).toFloat()
                dst[y * w + x] = sum / count

                val nextAdd = y + r + 1
                if (nextAdd < h) sum += temp[nextAdd * w + x]
                val nextSub = y - r
                if (nextSub >= 0) sum -= temp[nextSub * w + x]
            }
        }
        return dst
    }
}
