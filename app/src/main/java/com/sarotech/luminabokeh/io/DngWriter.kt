package com.sarotech.luminabokeh.io

import android.graphics.Bitmap
import java.io.BufferedOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.pow

/**
 * Pure Kotlin Spec-Compliant 16-bit Linear DNG (TIFF/EP + Adobe DNG 1.4) Writer.
 * Converts processed RGB pixels into true 16-bit Linear unsigned channels (0..65535)
 * with strictly ascending TIFF IFD tags, D65 ColorMatrix1, and AsShotNeutral metadata.
 */
object DngWriter {

    private const val TYPE_BYTE = 1
    private const val TYPE_ASCII = 2
    private const val TYPE_SHORT = 3
    private const val TYPE_LONG = 4
    private const val TYPE_RATIONAL = 5
    private const val TYPE_SRATIONAL = 10

    fun writeLinear16BitDng(bitmap: Bitmap, outputStream: OutputStream) {
        val width = bitmap.width
        val height = bitmap.height
        val modelBytes = "LuminaBokehPro\u0000".toByteArray(Charsets.US_ASCII)

        val linearLut = IntArray(256) { i ->
            val v = (i / 255.0).pow(2.2)
            (v * 65535.0).toInt().coerceIn(0, 65535)
        }

        val numEntries = 18
        val ifdOffset = 8
        val extraStart = ifdOffset + 2 + numEntries * 12 + 4

        val bitsPerSampleOffset = extraStart
        val modelOffset = bitsPerSampleOffset + 8
        val colorMatrixOffset = modelOffset + ((modelBytes.size + 3) and 3.inv())
        val asShotNeutralOffset = colorMatrixOffset + 72
        val pixelDataOffset = asShotNeutralOffset + 24

        val headerBuf = ByteBuffer.allocate(pixelDataOffset).order(ByteOrder.LITTLE_ENDIAN)

        // TIFF Header
        headerBuf.put('I'.code.toByte())
        headerBuf.put('I'.code.toByte())
        headerBuf.putShort(42)
        headerBuf.putInt(ifdOffset)

        headerBuf.putShort(numEntries.toShort())

        fun putEntry(tag: Int, type: Int, count: Int, valueOrOffset: Int) {
            headerBuf.putShort(tag.toShort())
            headerBuf.putShort(type.toShort())
            headerBuf.putInt(count)
            headerBuf.putInt(valueOrOffset)
        }

        val stripByteCount = width * height * 6

        // Strictly ascending Tag IDs (TIFF 6.0 / DNG 1.4 Specification)
        putEntry(254, TYPE_LONG, 1, 0)
        putEntry(256, TYPE_LONG, 1, width)
        putEntry(257, TYPE_LONG, 1, height)
        putEntry(258, TYPE_SHORT, 3, bitsPerSampleOffset)
        putEntry(259, TYPE_SHORT, 1, 1)
        putEntry(262, TYPE_SHORT, 1, 34892)
        putEntry(273, TYPE_LONG, 1, pixelDataOffset)
        putEntry(274, TYPE_SHORT, 1, 1)
        putEntry(277, TYPE_SHORT, 1, 3)
        putEntry(278, TYPE_LONG, 1, height)
        putEntry(279, TYPE_LONG, 1, stripByteCount)
        putEntry(284, TYPE_SHORT, 1, 1)
        putEntry(50706, TYPE_BYTE, 4, 0x00000401)
        putEntry(50707, TYPE_BYTE, 4, 0x00000101)
        putEntry(50708, TYPE_ASCII, modelBytes.size, modelOffset)
        putEntry(50721, TYPE_SRATIONAL, 9, colorMatrixOffset)
        putEntry(50728, TYPE_RATIONAL, 3, asShotNeutralOffset)
        putEntry(50778, TYPE_SHORT, 1, 21)

        headerBuf.putInt(0)

        headerBuf.position(bitsPerSampleOffset)
        headerBuf.putShort(16); headerBuf.putShort(16); headerBuf.putShort(16)

        headerBuf.position(modelOffset)
        headerBuf.put(modelBytes)

        val matrix = intArrayOf(
            32406, 10000, -15372, 10000, -4986, 10000,
            -9689, 10000, 18758, 10000, 415, 10000,
            557, 10000, -2040, 10000, 10570, 10000
        )
        headerBuf.position(colorMatrixOffset)
        for (m in matrix) headerBuf.putInt(m)

        headerBuf.position(asShotNeutralOffset)
        repeat(3) {
            headerBuf.putInt(1)
            headerBuf.putInt(1)
        }

        val buffered = BufferedOutputStream(outputStream, 131072)
        buffered.write(headerBuf.array())

        val rowPixels = IntArray(width)
        val rowBytes = ByteArray(width * 6)
        for (y in 0 until height) {
            bitmap.getPixels(rowPixels, 0, width, 0, y, width, 1)
            var bi = 0
            for (x in 0 until width) {
                val c = rowPixels[x]
                val r16 = linearLut[(c shr 16) and 0xFF]
                val g16 = linearLut[(c shr 8) and 0xFF]
                val b16 = linearLut[c and 0xFF]

                rowBytes[bi++] = (r16 and 0xFF).toByte()
                rowBytes[bi++] = ((r16 shr 8) and 0xFF).toByte()
                rowBytes[bi++] = (g16 and 0xFF).toByte()
                rowBytes[bi++] = ((g16 shr 8) and 0xFF).toByte()
                rowBytes[bi++] = (b16 and 0xFF).toByte()
                rowBytes[bi++] = ((b16 shr 8) and 0xFF).toByte()
            }
            buffered.write(rowBytes)
        }
        buffered.flush()
    }
}
