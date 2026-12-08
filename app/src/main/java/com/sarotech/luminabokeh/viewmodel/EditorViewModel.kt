package com.sarotech.luminabokeh.viewmodel

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Matrix
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.sarotech.luminabokeh.ai.ModelRegistry
import com.sarotech.luminabokeh.ai.OfflineAiPipeline
import com.sarotech.luminabokeh.io.ExportEngine
import com.sarotech.luminabokeh.io.ImageLoader
import com.sarotech.luminabokeh.model.AiMaps
import com.sarotech.luminabokeh.model.BokehShape
import com.sarotech.luminabokeh.model.EditParams
import com.sarotech.luminabokeh.model.ExportFormat
import com.sarotech.luminabokeh.model.LensStyle
import com.sarotech.luminabokeh.model.LoadedPhoto
import com.sarotech.luminabokeh.model.ModelAvailability
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class EditorUiState(
    val loadedPhoto: LoadedPhoto? = null,
    val aiMaps: AiMaps? = null,
    val editParams: EditParams = EditParams(),
    val isProcessing: Boolean = false,
    val statusText: String = "",
    val progress: Float = 0f,
    val isExporting: Boolean = false,
    val exportMessage: String? = null,
    val modelAvailability: ModelAvailability = ModelAvailability(false, false, false, false, false),
    val errorMessage: String? = null
)

class EditorViewModel(application: Application) : AndroidViewModel(application) {

    private val aiPipeline = OfflineAiPipeline(application.applicationContext)

    private val _uiState = MutableStateFlow(EditorUiState())
    val uiState: StateFlow<EditorUiState> = _uiState.asStateFlow()

    init {
        refreshModelAvailability()
    }

    fun refreshModelAvailability() {
        val avail = ModelRegistry.checkAvailability(getApplication())
        _uiState.update { it.copy(modelAvailability = avail) }
    }

    fun importOnnxModel(uri: Uri, targetFileName: String) {
        viewModelScope.launch {
            _uiState.update { it.copy(isProcessing = true, statusText = "Importing $targetFileName...", progress = 0.5f) }
            val ok = ModelRegistry.importModelFromUri(getApplication(), uri, targetFileName)
            refreshModelAvailability()
            _uiState.update {
                it.copy(
                    isProcessing = false,
                    statusText = if (ok) "Model imported: $targetFileName" else "Failed to import model",
                    progress = 1f,
                    errorMessage = if (ok) null else "Invalid or unreadable ONNX file."
                )
            }
            // Re-analyze current photo automatically if one is already open
            _uiState.value.loadedPhoto?.let { photo ->
                analyzeLoadedPhoto(photo)
            }
        }
    }

    fun loadPhoto(uri: Uri) {
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isProcessing = true,
                    statusText = "Importing Original Resolution Photo...",
                    progress = 0.08f,
                    errorMessage = null,
                    exportMessage = null
                )
            }
            try {
                val photo = ImageLoader.loadForEditing(getApplication(), uri)
                _uiState.update { it.copy(loadedPhoto = photo, editParams = EditParams()) }
                analyzeLoadedPhoto(photo)
            } catch (e: Throwable) {
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        errorMessage = "Photo import failed: ${e.message ?: "Unknown error"}"
                    )
                }
            }
        }
    }

    private suspend fun analyzeLoadedPhoto(photo: LoadedPhoto) {
        _uiState.update { it.copy(isProcessing = true, progress = 0.12f) }
        try {
            val maps = aiPipeline.analyzePhotoInitial(photo.previewBitmap) { stage, prog ->
                _uiState.update { it.copy(statusText = stage, progress = prog) }
            }
            _uiState.update { state ->
                state.copy(
                    aiMaps = maps,
                    editParams = state.editParams.copy(focusDepth = maps.lockedFocusDepth),
                    isProcessing = false,
                    statusText = maps.detectedMode
                )
            }
        } catch (e: Throwable) {
            _uiState.update {
                it.copy(
                    isProcessing = false,
                    errorMessage = "AI analysis error: ${e.message}"
                )
            }
        }
    }

    fun onTapToFocus(normX: Float, normY: Float) {
        val photo = _uiState.value.loadedPhoto ?: return
        if (_uiState.value.isProcessing || _uiState.value.isExporting) return

        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isProcessing = true,
                    editParams = it.editParams.copy(focusX = normX, focusY = normY),
                    statusText = "Detecting Tapped Subject...",
                    progress = 0.25f
                )
            }
            try {
                val maps = aiPipeline.refocusOnTap(photo.previewBitmap, normX, normY) { stage, prog ->
                    _uiState.update { it.copy(statusText = stage, progress = prog) }
                }
                _uiState.update { state ->
                    state.copy(
                        aiMaps = maps,
                        editParams = state.editParams.copy(
                            focusX = normX,
                            focusY = normY,
                            focusDepth = maps.lockedFocusDepth
                        ),
                        isProcessing = false,
                        statusText = maps.detectedMode
                    )
                }
            } catch (e: Throwable) {
                _uiState.update {
                    it.copy(isProcessing = false, errorMessage = "Tap focus error: ${e.message}")
                }
            }
        }
    }


    fun focusAllSubjects() {
        val photo = _uiState.value.loadedPhoto ?: return
        if (_uiState.value.isProcessing || _uiState.value.isExporting) return
        viewModelScope.launch {
            _uiState.update { it.copy(isProcessing = true, statusText = "Auto-Focusing All Subjects...", progress = 0.4f) }
            try {
                val maps = aiPipeline.focusAllSubjects(photo.previewBitmap) { stage, prog ->
                    _uiState.update { it.copy(statusText = stage, progress = prog) }
                }
                _uiState.update { state ->
                    state.copy(
                        aiMaps = maps,
                        editParams = state.editParams.copy(focusDepth = maps.lockedFocusDepth),
                        isProcessing = false,
                        statusText = maps.detectedMode
                    )
                }
            } catch (e: Throwable) {
                _uiState.update { it.copy(isProcessing = false, errorMessage = "Auto-focus error: ${e.message}") }
            }
        }
    }

    fun selectLensStyle(style: LensStyle) {
        _uiState.update { state ->
            state.copy(
                editParams = state.editParams.copy(
                    lensStyle = style,
                    bokehShape = style.defaultShape,
                    swirlIntensity = style.defaultSwirl,
                    highlightGlow = style.defaultGlow,
                    depthFalloff = style.defaultFalloff,
                    cineFlare = if (style.flareEnabled) 0.55f else 0.0f
                )
            )
        }
    }

    fun selectBokehShape(shape: BokehShape) {
        _uiState.update { it.copy(editParams = it.editParams.copy(bokehShape = shape)) }
    }

    fun updateParams(transform: (EditParams) -> EditParams) {
        _uiState.update { it.copy(editParams = transform(it.editParams)) }
    }

    fun rotate90() {
        val photo = _uiState.value.loadedPhoto ?: return
        if (_uiState.value.isProcessing) return
        viewModelScope.launch {
            val matrix = Matrix().apply { postRotate(90f) }
            val oldBmp = photo.previewBitmap
            val rotated = Bitmap.createBitmap(oldBmp, 0, 0, oldBmp.width, oldBmp.height, matrix, true)
            val updatedPhoto = photo.copy(
                originalWidth = photo.originalHeight,
                originalHeight = photo.originalWidth,
                previewBitmap = rotated
            )
            _uiState.update {
                it.copy(
                    loadedPhoto = updatedPhoto,
                    editParams = it.editParams.copy(rotationDegrees = (it.editParams.rotationDegrees + 90) % 360)
                )
            }
            analyzeLoadedPhoto(updatedPhoto)
        }
    }

    fun exportPhoto(format: ExportFormat) {
        val state = _uiState.value
        val photo = state.loadedPhoto ?: return
        val maps = state.aiMaps ?: return
        if (state.isExporting) return

        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isExporting = true,
                    statusText = "Starting Full-Resolution Export...",
                    progress = 0.05f,
                    exportMessage = null,
                    errorMessage = null
                )
            }
            val result = ExportEngine.exportFullResolution(
                context = getApplication(),
                loadedPhoto = photo,
                aiMaps = maps,
                params = state.editParams,
                format = format
            ) { msg, prog ->
                _uiState.update { it.copy(statusText = msg, progress = prog) }
            }

            result.fold(
                onSuccess = {
                    _uiState.update {
                        it.copy(
                            isExporting = false,
                            exportMessage = "Saved ${format.label} (${photo.originalWidth}x${photo.originalHeight}) to Gallery!"
                        )
                    }
                },
                onFailure = { err ->
                    _uiState.update {
                        it.copy(
                            isExporting = false,
                            errorMessage = "Export failed: ${err.message ?: "Unknown error"}"
                        )
                    }
                }
            )
        }
    }

    fun clearMessages() {
        _uiState.update { it.copy(errorMessage = null, exportMessage = null) }
    }
}
