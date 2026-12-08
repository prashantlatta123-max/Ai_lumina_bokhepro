package com.sarotech.luminabokeh.gl

import android.graphics.Bitmap
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLUtils
import com.sarotech.luminabokeh.model.AiMaps
import com.sarotech.luminabokeh.model.EditParams
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * Headless EGL14 Offscreen Overlapped Tiled GPU Renderer (6GB RAM / Mali-G52 Safe).
 * Uploads only a cropped padded tile (<= 1280x1280 px, ~6.5MB VRAM) per pass so even
 * 48MP / 108MP original photos NEVER exceed GL_MAX_TEXTURE_SIZE or crash GPU memory.
 */
object TiledBokehExporter {

    private const val TILE_SIZE = 1024
    private const val TILE_PAD = 128

    fun renderFullResolution(
        fullOriginal: Bitmap,
        aiMaps: AiMaps,
        params: EditParams,
        onProgress: (Float) -> Unit
    ): Bitmap {
        val fullW = fullOriginal.width
        val fullH = fullOriginal.height

        val display: EGLDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        val version = IntArray(2)
        EGL14.eglInitialize(display, version, 0, version, 1)

        val attribList = intArrayOf(
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_NONE
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val numConfigs = IntArray(1)
        EGL14.eglChooseConfig(display, attribList, 0, configs, 0, 1, numConfigs, 0)
        val eglConfig = configs[0] ?: throw IllegalStateException("EGLConfig unavailable")

        val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE)
        val context: EGLContext = EGL14.eglCreateContext(display, eglConfig, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)

        val surfW = TILE_SIZE + TILE_PAD * 2
        val surfH = TILE_SIZE + TILE_PAD * 2
        val surfAttribs = intArrayOf(
            EGL14.EGL_WIDTH, surfW,
            EGL14.EGL_HEIGHT, surfH,
            EGL14.EGL_NONE
        )
        val surface: EGLSurface = EGL14.eglCreatePbufferSurface(display, eglConfig, surfAttribs, 0)
        EGL14.eglMakeCurrent(display, surface, surface, context)

        val outputBitmap = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888)

        try {
            val programId = BokehGLRenderer.compileProgram(BokehShaders.VERTEX_SHADER, BokehShaders.FRAGMENT_SHADER)
            val texIds = IntArray(3)
            GLES30.glGenTextures(3, texIds, 0)

            // Upload compact 1080p Inpainted BG and packed Depth+Alpha maps (always safely < 4096px)
            uploadTex(texIds[1], aiMaps.inpaintedBgBitmap, generateMipmap = true)

            val n = aiMaps.width * aiMaps.height
            val packed = IntArray(n) { i ->
                val d = (aiMaps.depthMap[i].coerceIn(0f, 1f) * 255f).toInt()
                val a = (aiMaps.alphaMatte[i].coerceIn(0f, 1f) * 255f).toInt()
                (0xFF shl 24) or (d shl 16) or (a shl 8)
            }
            val depthAlphaBmp = Bitmap.createBitmap(packed, aiMaps.width, aiMaps.height, Bitmap.Config.ARGB_8888)
            uploadTex(texIds[2], depthAlphaBmp)
            depthAlphaBmp.recycle()

            val quad = floatArrayOf(
                -1f, -1f, 0f, 0f,
                 1f, -1f, 1f, 0f,
                -1f,  1f, 0f, 1f,
                 1f,  1f, 1f, 1f
            )
            val vb: FloatBuffer = ByteBuffer.allocateDirect(quad.size * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                    put(quad); position(0)
                }

            GLES30.glUseProgram(programId)
            GLES30.glUniform2f(GLES30.glGetUniformLocation(programId, "uScale"), 1f, 1f)
            GLES30.glUniform2f(GLES30.glGetUniformLocation(programId, "uTexelSize"), 1f / fullW, 1f / fullH)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, "uShowOriginal"), 0)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, "uLensStyle"), params.lensStyle.id)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, "uBokehShape"), params.bokehShape.id)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, "uSampleCount"), 96)

            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uBlurStrength"), params.blurStrengthNormalized())
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uFocusDepth"), params.focusDepth)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uDepthFalloff"), params.depthFalloff)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uHighlightGlow"), params.highlightGlow)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uSwirlIntensity"), params.swirlIntensity)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uGrainMatch"), params.grainMatch)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uCineFlare"), params.cineFlare)

            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uExposure"), params.exposure)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uContrast"), params.contrast)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uHighlights"), params.highlights)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uShadows"), params.shadows)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uWarmth"), params.warmth)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uTint"), params.tint)

            bindTex(programId, texIds[1], 1, "uInpaintedBgTex")
            bindTex(programId, texIds[2], 2, "uDepthAlphaTex")

            val cols = (fullW + TILE_SIZE - 1) / TILE_SIZE
            val rows = (fullH + TILE_SIZE - 1) / TILE_SIZE
            val totalTiles = cols * rows
            var doneTiles = 0

            val readBuffer = ByteBuffer.allocateDirect(surfW * surfH * 4).order(ByteOrder.nativeOrder())

            for (ty in 0 until rows) {
                for (tx in 0 until cols) {
                    val startX = tx * TILE_SIZE
                    val startY = ty * TILE_SIZE
                    val validW = min(TILE_SIZE, fullW - startX)
                    val validH = min(TILE_SIZE, fullH - startY)

                    // Clamp tile crop strictly inside fullOriginal bounds
                    val cropX0 = max(0, startX - TILE_PAD)
                    val cropY0 = max(0, startY - TILE_PAD)
                    val cropX1 = min(fullW, startX + validW + TILE_PAD)
                    val cropY1 = min(fullH, startY + validH + TILE_PAD)
                    val cropW = cropX1 - cropX0
                    val cropH = cropY1 - cropY0

                    // Upload ONLY this tile slice (~<= 1280x1280) to GPU VRAM
                    val tileOrigBmp = Bitmap.createBitmap(fullOriginal, cropX0, cropY0, cropW, cropH)
                    uploadTex(texIds[0], tileOrigBmp)
                    tileOrigBmp.recycle()
                    bindTex(programId, texIds[0], 0, "uOriginalTex")

                    GLES30.glViewport(0, 0, cropW, cropH)
                    GLES30.glUniform2f(
                        GLES30.glGetUniformLocation(programId, "uTileOffset"),
                        cropX0.toFloat() / fullW,
                        cropY0.toFloat() / fullH
                    )
                    GLES30.glUniform2f(
                        GLES30.glGetUniformLocation(programId, "uTileScale"),
                        cropW.toFloat() / fullW,
                        cropH.toFloat() / fullH
                    )

                    vb.position(0)
                    GLES30.glEnableVertexAttribArray(0)
                    GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, vb)
                    vb.position(2)
                    GLES30.glEnableVertexAttribArray(1)
                    GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, vb)

                    GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
                    GLES30.glFinish()

                    val readX = startX - cropX0
                    val readY = startY - cropY0
                    readBuffer.rewind()
                    GLES30.glReadPixels(readX, readY, validW, validH, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, readBuffer)

                    val byteCount = validW * validH * 4
                    val bytes = ByteArray(byteCount)
                    readBuffer.rewind()
                    readBuffer.get(bytes, 0, byteCount)
                    val tilePixels = IntArray(validW * validH)
                    for (i in tilePixels.indices) {
                        val bi = i * 4
                        val r = bytes[bi].toInt() and 0xFF
                        val g = bytes[bi + 1].toInt() and 0xFF
                        val b = bytes[bi + 2].toInt() and 0xFF
                        val a = bytes[bi + 3].toInt() and 0xFF
                        tilePixels[i] = (a shl 24) or (r shl 16) or (g shl 8) or b
                    }
                    outputBitmap.setPixels(tilePixels, 0, validW, startX, startY, validW, validH)

                    doneTiles++
                    onProgress(doneTiles.toFloat() / totalTiles.toFloat())
                }
            }

            GLES30.glDeleteTextures(3, texIds, 0)
            GLES30.glDeleteProgram(programId)
        } finally {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            EGL14.eglDestroySurface(display, surface)
            EGL14.eglDestroyContext(display, context)
            EGL14.eglTerminate(display)
        }

        return outputBitmap
    }

    private fun uploadTex(texId: Int, bmp: Bitmap, generateMipmap: Boolean = false) {
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, if (generateMipmap) GLES30.GL_LINEAR_MIPMAP_LINEAR else GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0)
        if (generateMipmap) GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)
    }

    private fun bindTex(programId: Int, texId: Int, unit: Int, name: String) {
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + unit)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, name), unit)
    }
}
