package com.sarotech.luminabokeh.ui

import android.opengl.GLSurfaceView
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddPhotoAlternate
import androidx.compose.material.icons.filled.Camera
import androidx.compose.material.icons.filled.CenterFocusStrong
import androidx.compose.material.icons.filled.Compare
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.OpenInNew
import androidx.compose.material.icons.filled.RotateRight
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import kotlinx.coroutines.delay
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.sarotech.luminabokeh.R
import com.sarotech.luminabokeh.ai.ModelRegistry
import com.sarotech.luminabokeh.gl.BokehGLRenderer
import com.sarotech.luminabokeh.model.BokehShape
import com.sarotech.luminabokeh.model.EditParams
import com.sarotech.luminabokeh.model.ExportFormat
import com.sarotech.luminabokeh.model.LensStyle
import com.sarotech.luminabokeh.viewmodel.EditorViewModel
import java.util.Locale
import kotlin.math.roundToInt

private val PureDark = Color(0xFF0A0A0C)
private val CardDark = Color(0xFF151519)
private val BurgundyAccent = Color(0xFF800020)
private val GoldAccent = Color(0xFFD4AF37)
private val SubtleBorder = Color(0xFF2A2A32)

private const val SAROTECH_GITHUB_URL = "https://github.com/prashantlatta123-max"

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun EditorScreen(viewModel: EditorViewModel) {
    val state by viewModel.uiState.collectAsState()
    val renderer = remember { BokehGLRenderer() }
    var glViewRef by remember { mutableStateOf<GLSurfaceView?>(null) }
    val lifecycleOwner = LocalLifecycleOwner.current
    val uriHandler = LocalUriHandler.current

    var activeTab by remember { mutableIntStateOf(0) } // 0 = ZEISS Bokeh, 1 = Basic Edit
    var showExportSheet by remember { mutableStateOf(false) }
    var showModelsDialog by remember { mutableStateOf(false) }
    var showAboutDialog by remember { mutableStateOf(false) }
    var pendingModelTarget by remember { mutableStateOf<String?>(null) }
    var canvasSize by remember { mutableStateOf(IntSize.Zero) }
    var showOriginal by remember { mutableStateOf(false) }
    var showFocusRing by remember { mutableStateOf(false) }

    LaunchedEffect(state.editParams.focusX, state.editParams.focusY) {
        if (state.loadedPhoto != null) {
            showFocusRing = true
            delay(1500)
            showFocusRing = false
        }
    }

    // Properly pause/resume GLSurfaceView with Android Lifecycle (prevents black screen on Mali GPUs)
    DisposableEffect(lifecycleOwner, glViewRef) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> glViewRef?.onResume()
                Lifecycle.Event.ON_PAUSE -> glViewRef?.onPause()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
        }
    }

    val photoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) viewModel.loadPhoto(uri)
    }

    val modelFilePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        val target = pendingModelTarget
        if (uri != null && target != null) {
            viewModel.importOnnxModel(uri, target)
        }
    }

    // Sync scene textures to OpenGL renderer whenever AI maps update
    LaunchedEffect(state.loadedPhoto, state.aiMaps) {
        val photo = state.loadedPhoto
        val maps = state.aiMaps
        if (photo != null && maps != null) {
            renderer.updateScene(photo.previewBitmap, maps)
            glViewRef?.requestRender()
        }
    }

    // Sync real-time slider edits to OpenGL renderer (60 FPS)
    LaunchedEffect(state.editParams, showOriginal) {
        renderer.updateParams(state.editParams)
        renderer.setShowOriginal(showOriginal)
        glViewRef?.requestRender()
    }

    Scaffold(
        containerColor = PureDark,
        topBar = {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(PureDark)
                    .padding(horizontal = 10.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.weight(1f)
                ) {
                    IconButton(onClick = {
                        photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    }) {
                        Icon(Icons.Default.AddPhotoAlternate, contentDescription = "Import Photo", tint = Color.White)
                    }
                    Column {
                        Text("Lumina Bokeh Pro", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 15.sp)
                        val subtitle = state.loadedPhoto?.let {
                            "${it.originalWidth}×${it.originalHeight} • ${state.aiMaps?.detectedMode ?: "Loading"}"
                        } ?: "SAROTECH • Offline AI Portrait"
                        Text(subtitle, color = GoldAccent, fontSize = 11.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }
                }

                Row(verticalAlignment = Alignment.CenterVertically) {
                    IconButton(onClick = { showModelsDialog = true }) {
                        Icon(
                            Icons.Default.Memory,
                            contentDescription = "AI Engine Models",
                            tint = if (state.modelAvailability.hasDepthModel) Color(0xFF4CAF50) else GoldAccent
                        )
                    }
                    if (state.loadedPhoto != null) {
                        IconButton(onClick = { viewModel.focusAllSubjects() }) {
                            Icon(
                                Icons.Default.CenterFocusStrong,
                                contentDescription = "Auto Focus All Subjects",
                                tint = GoldAccent
                            )
                        }
                        IconButton(onClick = { showOriginal = !showOriginal }) {
                            Icon(
                                Icons.Default.Compare,
                                contentDescription = "Before / After",
                                tint = if (showOriginal) GoldAccent else Color.White
                            )
                        }
                    }
                    IconButton(onClick = { showAboutDialog = true }) {
                        Icon(Icons.Default.Info, contentDescription = "About SAROTECH", tint = Color.White)
                    }
                    if (state.loadedPhoto != null) {
                        Button(
                            onClick = { showExportSheet = true },
                            colors = ButtonDefaults.buttonColors(containerColor = BurgundyAccent, contentColor = Color.White),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Icon(Icons.Default.Download, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("Export", fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            }
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            // Live OpenGL ES 3.0 Viewport + Exact Aspect-Fit Tap-to-Focus Reticle
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .background(PureDark)
                    .onSizeChanged { canvasSize = it }
                    .pointerInput(state.loadedPhoto, canvasSize) {
                        detectTapGestures { offset ->
                            val photo = state.loadedPhoto
                            if (photo != null && canvasSize.width > 0 && canvasSize.height > 0) {
                                val viewW = canvasSize.width.toFloat()
                                val viewH = canvasSize.height.toFloat()
                                val imgW = photo.previewBitmap.width.toFloat()
                                val imgH = photo.previewBitmap.height.toFloat()

                                val viewAspect = viewW / viewH
                                val imgAspect = imgW / imgH
                                val drawW = if (imgAspect > viewAspect) viewW else viewH * imgAspect
                                val drawH = if (imgAspect > viewAspect) viewW / imgAspect else viewH
                                val left = (viewW - drawW) * 0.5f
                                val top = (viewH - drawH) * 0.5f

                                // Convert screen tap strictly into normalized photo coordinates [0..1]
                                val nx = ((offset.x - left) / drawW).coerceIn(0.02f, 0.98f)
                                val ny = ((offset.y - top) / drawH).coerceIn(0.02f, 0.98f)
                                viewModel.onTapToFocus(nx, ny)
                            }
                        }
                    },
                contentAlignment = Alignment.Center
            ) {
                if (state.loadedPhoto == null) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        modifier = Modifier.padding(horizontal = 24.dp)
                    ) {
                        Image(
                            painter = painterResource(id = R.drawable.sarotech_logo),
                            contentDescription = "SAROTECH Logo",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier
                                .size(92.dp)
                                .clip(RoundedCornerShape(22.dp))
                                .border(1.dp, GoldAccent.copy(alpha = 0.5f), RoundedCornerShape(22.dp))
                        )
                        Spacer(Modifier.height(16.dp))
                        Text("Lumina Bokeh Pro", color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.height(6.dp))
                        Text(
                            "Full-Res Import • Tap-to-Focus • ZEISS Optical Bokeh • JPG/PNG/DNG",
                            color = Color.Gray,
                            fontSize = 12.sp,
                            textAlign = TextAlign.Center
                        )
                        Spacer(Modifier.height(22.dp))
                        Button(
                            onClick = {
                                photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                            },
                            colors = ButtonDefaults.buttonColors(containerColor = BurgundyAccent, contentColor = Color.White),
                            shape = RoundedCornerShape(14.dp),
                            contentPadding = PaddingValues(horizontal = 24.dp, vertical = 12.dp)
                        ) {
                            Text("Select Photo from Gallery", color = Color.White, fontWeight = FontWeight.SemiBold)
                        }
                        Spacer(Modifier.height(14.dp))
                        TextButton(onClick = { showAboutDialog = true }) {
                            Text("SAROTECH • By Prashant Latta", color = GoldAccent, fontSize = 12.sp)
                        }
                    }
                } else {
                    val photo = state.loadedPhoto!!
                    AndroidView(
                        modifier = Modifier.fillMaxSize(),
                        factory = { ctx ->
                            GLSurfaceView(ctx).apply {
                                setEGLContextClientVersion(3)
                                setRenderer(renderer)
                                renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
                                glViewRef = this
                            }
                        }
                    )

                    // Aspect-Fit Accurate Tap-to-Focus Reticle Ring
                    if (showFocusRing && !showOriginal && canvasSize.width > 0 && canvasSize.height > 0) {
                        val viewW = canvasSize.width.toFloat()
                        val viewH = canvasSize.height.toFloat()
                        val imgAspect = photo.previewBitmap.width.toFloat() / photo.previewBitmap.height.toFloat()
                        val viewAspect = viewW / viewH
                        val drawW = if (imgAspect > viewAspect) viewW else viewH * imgAspect
                        val drawH = if (imgAspect > viewAspect) viewW / imgAspect else viewH
                        val left = (viewW - drawW) * 0.5f
                        val top = (viewH - drawH) * 0.5f

                        val px = (left + state.editParams.focusX * drawW).roundToInt() - 28
                        val py = (top + state.editParams.focusY * drawH).roundToInt() - 28
                        Box(
                            modifier = Modifier
                                .align(Alignment.TopStart)
                                .offset { IntOffset(px, py) }
                                .size(56.dp)
                                .border(1.8.dp, GoldAccent.copy(alpha = 0.85f), CircleShape)
                        )
                    }

                    // Before/After badge
                    if (showOriginal) {
                        Surface(
                            modifier = Modifier.align(Alignment.TopCenter).padding(top = 12.dp),
                            color = Color.Black.copy(alpha = 0.7f),
                            shape = RoundedCornerShape(20.dp)
                        ) {
                            Text(
                                "ORIGINAL",
                                color = GoldAccent,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp)
                            )
                        }
                    }
                }

                // Processing / Exporting Progress Overlay
                if (state.isProcessing || state.isExporting) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(Color.Black.copy(alpha = 0.65f)),
                        contentAlignment = Alignment.Center
                    ) {
                        Card(
                            colors = CardDefaults.cardColors(containerColor = CardDark),
                            border = BorderStroke(1.dp, SubtleBorder),
                            shape = RoundedCornerShape(16.dp),
                            modifier = Modifier.padding(24.dp)
                        ) {
                            Column(
                                modifier = Modifier.padding(20.dp),
                                horizontalAlignment = Alignment.CenterHorizontally
                            ) {
                                CircularProgressIndicator(color = GoldAccent)
                                Spacer(Modifier.height(14.dp))
                                Text(state.statusText, color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.Medium)
                                Spacer(Modifier.height(10.dp))
                                LinearProgressIndicator(
                                    progress = { state.progress.coerceIn(0f, 1f) },
                                    color = BurgundyAccent,
                                    trackColor = SubtleBorder,
                                    modifier = Modifier.width(220.dp)
                                )
                            }
                        }
                    }
                }
            }

            // Status / Feedback Banner
            val bannerMsg = state.errorMessage ?: state.exportMessage
            if (bannerMsg != null) {
                Surface(
                    modifier = Modifier.fillMaxWidth().clickable { viewModel.clearMessages() },
                    color = if (state.errorMessage != null) Color(0xFF5C1111) else Color(0xFF143D22)
                ) {
                    Text(
                        bannerMsg,
                        color = Color.White,
                        fontSize = 12.sp,
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)
                    )
                }
            }

            // Bottom Control Dock (Only when a photo is loaded)
            if (state.loadedPhoto != null) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(CardDark)
                        .border(1.dp, SubtleBorder)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        TabPill(
                            title = "ZEISS Bokeh",
                            icon = Icons.Default.Camera,
                            selected = activeTab == 0,
                            modifier = Modifier.weight(1f),
                            onClick = { activeTab = 0 }
                        )
                        TabPill(
                            title = "Basic Edit",
                            icon = Icons.Default.Tune,
                            selected = activeTab == 1,
                            modifier = Modifier.weight(1f),
                            onClick = { activeTab = 1 }
                        )
                    }

                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(235.dp)
                            .verticalScroll(rememberScrollState())
                            .padding(horizontal = 14.dp, vertical = 6.dp)
                    ) {
                        if (activeTab == 0) {
                            ZeissBokehControls(
                                params = state.editParams,
                                onLensSelect = { viewModel.selectLensStyle(it) },
                                onShapeSelect = { viewModel.selectBokehShape(it) },
                                onParamsChange = { viewModel.updateParams(it) }
                            )
                        } else {
                            BasicEditControls(
                                params = state.editParams,
                                onParamsChange = { viewModel.updateParams(it) },
                                onRotate90 = { viewModel.rotate90() }
                            )
                        }
                    }
                }
            }
        }
    }

    // Export Modal Bottom Sheet (JPG 100%, PNG Lossless, DNG 16-bit)
    if (showExportSheet) {
        ModalBottomSheet(
            onDismissRequest = { showExportSheet = false },
            containerColor = CardDark
        ) {
            Column(modifier = Modifier.padding(20.dp)) {
                Text("Export Full Original Resolution", color = Color.White, fontSize = 18.sp, fontWeight = FontWeight.Bold)
                state.loadedPhoto?.let {
                    Text(
                        "Output Size: ${it.originalWidth} × ${it.originalHeight} px (Zero Downscaling)",
                        color = GoldAccent,
                        fontSize = 12.sp
                    )
                }
                Spacer(Modifier.height(16.dp))
                ExportFormat.entries.forEach { fmt ->
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 5.dp)
                            .clickable {
                                showExportSheet = false
                                viewModel.exportPhoto(fmt)
                            },
                        colors = CardDefaults.cardColors(containerColor = PureDark),
                        border = BorderStroke(1.dp, SubtleBorder),
                        shape = RoundedCornerShape(14.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(16.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(fmt.label, color = Color.White, fontWeight = FontWeight.Bold, fontSize = 15.sp)
                                Text(fmt.description, color = Color.Gray, fontSize = 12.sp)
                            }
                            Icon(Icons.Default.Download, contentDescription = null, tint = GoldAccent)
                        }
                    }
                }
                Spacer(Modifier.height(20.dp))
            }
        }
    }

    // Offline AI Engine Status & Optional Pro Add-ons Dialog
    if (showModelsDialog) {
        val avail = state.modelAvailability
        AlertDialog(
            onDismissRequest = { showModelsDialog = false },
            containerColor = CardDark,
            title = { Text("Offline AI Engine Status", color = Color.White, fontWeight = FontWeight.Bold) },
            text = {
                Column(
                    modifier = Modifier.verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text("In-Built Core AI Engines", color = GoldAccent, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    BuiltInRow("Google AI Subject & Hair Cutout", "In-Built • Multi-Subject Active")
                    BuiltInRow("Fast Guided Filter & Edge Inpaint", "In-Built • Zero Halo Engine")
                    ModelRow("Depth Anything V2 (3D Depth)", ModelRegistry.DEPTH_MODEL, avail.hasDepthModel) {
                        pendingModelTarget = ModelRegistry.DEPTH_MODEL
                        modelFilePicker.launch(arrayOf("*/*"))
                    }

                    Spacer(Modifier.height(4.dp))
                    HorizontalDivider(color = SubtleBorder)
                    Spacer(Modifier.height(2.dp))
                    Text("Optional Pro ONNX Add-ons", color = Color.Gray, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)

                    ModelRow("EdgeSAM Encoder (Optional)", ModelRegistry.SAM_ENCODER, avail.hasSamEncoder) {
                        pendingModelTarget = ModelRegistry.SAM_ENCODER
                        modelFilePicker.launch(arrayOf("*/*"))
                    }
                    ModelRow("EdgeSAM Decoder (Optional)", ModelRegistry.SAM_DECODER, avail.hasSamDecoder) {
                        pendingModelTarget = ModelRegistry.SAM_DECODER
                        modelFilePicker.launch(arrayOf("*/*"))
                    }
                    ModelRow("ViTMatte-S Hair (Optional)", ModelRegistry.VITMATTE_MODEL, avail.hasVitMatte) {
                        pendingModelTarget = ModelRegistry.VITMATTE_MODEL
                        modelFilePicker.launch(arrayOf("*/*"))
                    }
                    ModelRow("BiRefNet Matte (Optional)", ModelRegistry.BIREFNET_MODEL, avail.hasBiRefNet) {
                        pendingModelTarget = ModelRegistry.BIREFNET_MODEL
                        modelFilePicker.launch(arrayOf("*/*"))
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { showModelsDialog = false }) {
                    Text("Close", color = GoldAccent)
                }
            }
        )
    }

    // About SAROTECH Dialog
    if (showAboutDialog) {
        AlertDialog(
            onDismissRequest = { showAboutDialog = false },
            containerColor = CardDark,
            title = null,
            text = {
                Column(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Image(
                        painter = painterResource(id = R.drawable.sarotech_logo),
                        contentDescription = "SAROTECH App Logo",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .size(86.dp)
                            .clip(RoundedCornerShape(20.dp))
                            .border(1.5.dp, GoldAccent, RoundedCornerShape(20.dp))
                    )
                    Spacer(Modifier.height(12.dp))
                    Text(
                        "Lumina Bokeh Pro",
                        color = Color.White,
                        fontSize = 19.sp,
                        fontWeight = FontWeight.Bold
                    )
                    Text(
                        "Version 1.0.0 • Offline Optical AI Engine",
                        color = Color.Gray,
                        fontSize = 11.sp
                    )
                    Spacer(Modifier.height(14.dp))
                    HorizontalDivider(color = SubtleBorder)
                    Spacer(Modifier.height(14.dp))

                    Surface(
                        color = BurgundyAccent.copy(alpha = 0.28f),
                        border = BorderStroke(1.dp, GoldAccent.copy(alpha = 0.65f)),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier.padding(vertical = 12.dp, horizontal = 14.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                "SAROTECH",
                                color = GoldAccent,
                                fontSize = 18.sp,
                                fontWeight = FontWeight.ExtraBold,
                                letterSpacing = 2.sp
                            )
                            Spacer(Modifier.height(4.dp))
                            Text(
                                "By Prashant Latta",
                                color = Color.White,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.Medium
                            )
                        }
                    }

                    Spacer(Modifier.height(14.dp))
                    OutlinedButton(
                        onClick = {
                            try {
                                uriHandler.openUri(SAROTECH_GITHUB_URL)
                            } catch (_: Throwable) {
                                // Ignore if no browser available
                            }
                        },
                        border = BorderStroke(1.dp, GoldAccent),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Icon(
                            Icons.Default.OpenInNew,
                            contentDescription = null,
                            tint = GoldAccent,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            "github.com/prashantlatta123-max",
                            color = Color.White,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                    }

                    Spacer(Modifier.height(12.dp))
                    Text(
                        "6GB RAM Optimized • Sequential ONNX AI • 100% Offline • Zero Ads",
                        color = Color.Gray,
                        fontSize = 10.sp,
                        textAlign = TextAlign.Center
                    )
                }
            },
            confirmButton = {
                TextButton(onClick = { showAboutDialog = false }) {
                    Text("Close", color = GoldAccent, fontWeight = FontWeight.Bold)
                }
            }
        )
    }
}

@Composable
private fun BuiltInRow(label: String, status: String) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(PureDark)
            .padding(10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(label, color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
            Text(status, color = Color(0xFF4CAF50), fontSize = 11.sp)
        }
        Text("READY", color = Color(0xFF4CAF50), fontSize = 11.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun ModelRow(label: String, fileName: String, installed: Boolean, onImport: () -> Unit) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(PureDark)
            .padding(10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(label, color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
            Text(
                if (installed) "Installed ($fileName)" else "Optional ($fileName)",
                color = if (installed) Color(0xFF4CAF50) else Color.Gray,
                fontSize = 11.sp
            )
        }
        TextButton(onClick = onImport) {
            Text(if (installed) "Replace" else "Import", color = GoldAccent, fontSize = 12.sp)
        }
    }
}

@Composable
private fun TabPill(
    title: String,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    selected: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    Surface(
        modifier = modifier.clickable(onClick = onClick),
        color = if (selected) BurgundyAccent else PureDark,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, if (selected) GoldAccent else SubtleBorder)
    ) {
        Row(
            modifier = Modifier.padding(vertical = 8.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(icon, contentDescription = null, tint = Color.White, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text(title, color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
        }
    }
}

@Composable
private fun ZeissBokehControls(
    params: EditParams,
    onLensSelect: (LensStyle) -> Unit,
    onShapeSelect: (BokehShape) -> Unit,
    onParamsChange: ((EditParams) -> EditParams) -> Unit
) {
    Text("Vivo ZEISS Lens Styles", color = GoldAccent, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
    Spacer(Modifier.height(6.dp))
    LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        items(LensStyle.entries) { style ->
            val selected = params.lensStyle == style
            Surface(
                modifier = Modifier.clickable { onLensSelect(style) },
                color = if (selected) BurgundyAccent else PureDark,
                border = BorderStroke(1.dp, if (selected) GoldAccent else SubtleBorder),
                shape = RoundedCornerShape(12.dp)
            ) {
                Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
                    Text(style.title, color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    Text(style.subtitle, color = Color.LightGray, fontSize = 10.sp)
                }
            }
        }
    }

    Spacer(Modifier.height(10.dp))
    Text("Aperture Shape", color = GoldAccent, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
    Spacer(Modifier.height(6.dp))
    LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        items(BokehShape.entries) { shape ->
            val selected = params.bokehShape == shape
            Surface(
                modifier = Modifier.clickable { onShapeSelect(shape) },
                color = if (selected) GoldAccent else PureDark,
                border = BorderStroke(1.dp, SubtleBorder),
                shape = RoundedCornerShape(10.dp)
            ) {
                Text(
                    shape.label,
                    color = if (selected) Color.Black else Color.White,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                )
            }
        }
    }

    Spacer(Modifier.height(10.dp))
    val bokehBlurSlider = params.blurStrengthNormalized()
    ProSlider(
        label = "Aperture (DSLR Blur)",
        valueText = String.format(Locale.US, "f/%.2f", params.apertureFStop),
        value = bokehBlurSlider,
        range = 0f..1f
    ) { normBlur ->
        // Map 0.0 (left) -> f/16.0, 1.0 (right) -> f/0.95 smoothly
        val invMin = 1f / 16.0f
        val invMax = 1f / 0.95f
        val fStop = (1f / (invMin + normBlur * (invMax - invMin))).coerceIn(0.95f, 16.0f)
        onParamsChange { it.copy(apertureFStop = fStop) }
    }

    ProSlider(
        label = "Bokeh Highlight Glow",
        valueText = "${(params.highlightGlow * 100).roundToInt()}%",
        value = params.highlightGlow,
        range = 0f..1f
    ) { v -> onParamsChange { it.copy(highlightGlow = v) } }

    ProSlider(
        label = "Biotar Swirl / Cat's Eye",
        valueText = "${(params.swirlIntensity * 100).roundToInt()}%",
        value = params.swirlIntensity,
        range = 0f..1f
    ) { v -> onParamsChange { it.copy(swirlIntensity = v) } }

    ProSlider(
        label = "Depth Falloff Transition",
        valueText = String.format(Locale.US, "%.2f", params.depthFalloff),
        value = params.depthFalloff,
        range = 0.3f..2.2f
    ) { v -> onParamsChange { it.copy(depthFalloff = v) } }

    ProSlider(
        label = "Sensor Grain Matching",
        valueText = "${(params.grainMatch * 100).roundToInt()}%",
        value = params.grainMatch,
        range = 0f..1f
    ) { v -> onParamsChange { it.copy(grainMatch = v) } }
}

@Composable
private fun BasicEditControls(
    params: EditParams,
    onParamsChange: ((EditParams) -> EditParams) -> Unit,
    onRotate90: () -> Unit
) {
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
        OutlinedButton(
            onClick = onRotate90,
            border = BorderStroke(1.dp, GoldAccent),
            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp)
        ) {
            Icon(Icons.Default.RotateRight, contentDescription = null, tint = GoldAccent, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text("Rotate 90°", color = Color.White, fontSize = 12.sp)
        }
    }

    ProSlider("Exposure", String.format(Locale.US, "%+.2f EV", params.exposure), params.exposure, -2f..2f) { v ->
        onParamsChange { it.copy(exposure = v) }
    }
    ProSlider("Contrast", "${(params.contrast * 100).roundToInt()}", params.contrast, -1f..1f) { v ->
        onParamsChange { it.copy(contrast = v) }
    }
    ProSlider("Highlights", "${(params.highlights * 100).roundToInt()}", params.highlights, -1f..1f) { v ->
        onParamsChange { it.copy(highlights = v) }
    }
    ProSlider("Shadows", "${(params.shadows * 100).roundToInt()}", params.shadows, -1f..1f) { v ->
        onParamsChange { it.copy(shadows = v) }
    }
    ProSlider("Warmth", "${(params.warmth * 100).roundToInt()}", params.warmth, -1f..1f) { v ->
        onParamsChange { it.copy(warmth = v) }
    }
    ProSlider("Tint", "${(params.tint * 100).roundToInt()}", params.tint, -1f..1f) { v ->
        onParamsChange { it.copy(tint = v) }
    }
}

@Composable
private fun ProSlider(
    label: String,
    valueText: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit
) {
    Column(modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(label, color = Color.LightGray, fontSize = 12.sp)
            Text(valueText, color = GoldAccent, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
        }
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = range,
            colors = SliderDefaults.colors(
                thumbColor = GoldAccent,
                activeTrackColor = BurgundyAccent,
                inactiveTrackColor = SubtleBorder
            )
        )
    }
}
