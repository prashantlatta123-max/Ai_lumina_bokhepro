package com.sarotech.luminabokeh.gl

import android.graphics.Bitmap
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import com.sarotech.luminabokeh.model.AiMaps
import com.sarotech.luminabokeh.model.EditParams
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

class BokehGLRenderer : GLSurfaceView.Renderer {

    private var programId = 0
    private var texOriginal = 0
    private var texInpaintedBg = 0
    private var texDepthAlpha = 0

    private var viewWidth = 1
    private var viewHeight = 1
    private var imageWidth = 1
    private var imageHeight = 1

    @Volatile private var pendingOriginal: Bitmap? = null
    @Volatile private var pendingAiMaps: AiMaps? = null
    @Volatile private var currentParams: EditParams = EditParams()
    @Volatile private var showOriginal: Boolean = false
    @Volatile private var hasTextures: Boolean = false

    private val quadVertices = floatArrayOf(
        -1f, -1f, 0f, 1f,
         1f, -1f, 1f, 1f,
        -1f,  1f, 0f, 0f,
         1f,  1f, 1f, 0f
    )

    private val vertexBuffer: FloatBuffer = ByteBuffer
        .allocateDirect(quadVertices.size * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
        .apply {
            put(quadVertices)
            position(0)
        }

    fun updateScene(originalBitmap: Bitmap, aiMaps: AiMaps) {
        pendingOriginal = originalBitmap
        pendingAiMaps = aiMaps
    }

    fun updateParams(params: EditParams) {
        currentParams = params
    }

    fun setShowOriginal(show: Boolean) {
        showOriginal = show
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0.04f, 0.04f, 0.05f, 1f)
        programId = compileProgram(BokehShaders.VERTEX_SHADER, BokehShaders.FRAGMENT_SHADER)
        val ids = IntArray(3)
        GLES30.glGenTextures(3, ids, 0)
        texOriginal = ids[0]
        texInpaintedBg = ids[1]
        texDepthAlpha = ids[2]
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewWidth = width.coerceAtLeast(1)
        viewHeight = height.coerceAtLeast(1)
        GLES30.glViewport(0, 0, viewWidth, viewHeight)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)

        val orig = pendingOriginal
        val maps = pendingAiMaps
        if (orig != null && maps != null) {
            uploadTextures(orig, maps)
            pendingOriginal = null
            pendingAiMaps = null
            hasTextures = true
        }

        if (!hasTextures || programId == 0) return

        val params = currentParams
        GLES30.glUseProgram(programId)

        // Compute aspect-fit scale so image never stretches
        val viewAspect = viewWidth.toFloat() / viewHeight.toFloat()
        val imgAspect = imageWidth.toFloat() / imageHeight.toFloat()
        val scaleX = if (imgAspect > viewAspect) 1f else imgAspect / viewAspect
        val scaleY = if (imgAspect > viewAspect) viewAspect / imgAspect else 1f

        GLES30.glUniform2f(GLES30.glGetUniformLocation(programId, "uScale"), scaleX, scaleY)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(programId, "uTileOffset"), 0f, 0f)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(programId, "uTileScale"), 1f, 1f)
        GLES30.glUniform2f(
            GLES30.glGetUniformLocation(programId, "uTexelSize"),
            1f / imageWidth.toFloat(),
            1f / imageHeight.toFloat()
        )

        GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, "uShowOriginal"), if (showOriginal) 1 else 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, "uLensStyle"), params.lensStyle.id)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, "uBokehShape"), params.bokehShape.id)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, "uSampleCount"), 56)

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

        bindTexture(texOriginal, 0, "uOriginalTex")
        bindTexture(texInpaintedBg, 1, "uInpaintedBgTex")
        bindTexture(texDepthAlpha, 2, "uDepthAlphaTex")

        vertexBuffer.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, vertexBuffer)

        vertexBuffer.position(2)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, vertexBuffer)

        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
    }

    private fun uploadTextures(original: Bitmap, maps: AiMaps) {
        imageWidth = original.width
        imageHeight = original.height

        uploadBitmapToTexture(texOriginal, original)
        uploadBitmapToTexture(texInpaintedBg, maps.inpaintedBgBitmap, generateMipmap = true)

        // Pack Depth (R) and AlphaMatte (G) into a single high-speed RG texture
        val n = maps.width * maps.height
        val packedPixels = IntArray(n) { i ->
            val d = (maps.depthMap[i].coerceIn(0f, 1f) * 255f).toInt()
            val a = (maps.alphaMatte[i].coerceIn(0f, 1f) * 255f).toInt()
            (0xFF shl 24) or (d shl 16) or (a shl 8)
        }
        val depthAlphaBmp = Bitmap.createBitmap(packedPixels, maps.width, maps.height, Bitmap.Config.ARGB_8888)
        uploadBitmapToTexture(texDepthAlpha, depthAlphaBmp)
        depthAlphaBmp.recycle()
    }

    private fun uploadBitmapToTexture(texId: Int, bmp: Bitmap, generateMipmap: Boolean = false) {
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, if (generateMipmap) GLES30.GL_LINEAR_MIPMAP_LINEAR else GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0)
        if (generateMipmap) GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)
    }

    private fun bindTexture(texId: Int, unit: Int, uniformName: String) {
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + unit)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(programId, uniformName), unit)
    }

    companion object {
        fun compileProgram(vsSource: String, fsSource: String): Int {
            val vs = compileShader(GLES30.GL_VERTEX_SHADER, vsSource)
            val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fsSource)
            val prog = GLES30.glCreateProgram()
            GLES30.glAttachShader(prog, vs)
            GLES30.glAttachShader(prog, fs)
            GLES30.glLinkProgram(prog)
            GLES30.glDeleteShader(vs)
            GLES30.glDeleteShader(fs)
            return prog
        }

        private fun compileShader(type: Int, source: String): Int {
            val shader = GLES30.glCreateShader(type)
            GLES30.glShaderSource(shader, source)
            GLES30.glCompileShader(shader)
            return shader
        }
    }
}
