package com.example.deteksihamacabai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.*
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.BugReport
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.Eco
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.ImageSearch
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class Detection(
    val box: RectF,
    val label: String,
    val score: Float
)

data class ScanHistoryItem(
    val id: Long,
    val timestamp: String,
    val source: String,
    val bitmap: Bitmap,
    val detections: List<Detection>
)

data class PestInfo(
    val name: String,
    val scientificName: String,
    val symptoms: String,
    val solution: String,
    val themeColor: Color,
    val androidColor: Int
)

fun getPestInfo(label: String): PestInfo {
    return when (label) {
        "Kutu Daun" -> PestInfo(
            name = "Kutu Daun",
            scientificName = "Myzus persicae / Aphis gossypii",
            symptoms = "Daun muda mengeriting ke bawah, pertumbuhan kerdil, dan terdapat embun jelaga hitam akibat cairan manis yang dikeluarkan kutu.",
            solution = "Pangkas bagian daun yang terserang parah, semprotkan pestisida nabati (ekstrak daun mimba/bawang putih) atau insektisida berbahan aktif Imidakloprid / Abamektin.",
            themeColor = Color(0xFF8E24AA),
            androidColor = android.graphics.Color.rgb(142, 36, 170)
        )
        "Kutu Kebul" -> PestInfo(
            name = "Kutu Kebul",
            scientificName = "Bemisia tabaci",
            symptoms = "Bercak klorosis (kuning) pada daun, daun keriting menguning (vektor utama Virus Gemini / penyakit bule pada cabai).",
            solution = "Pasang perangkap likat kuning (yellow sticky trap), bersihkan gulma di sekitar lahan, dan gunakan insektisida berbahan aktif Tiametoksam atau Piriproksifen.",
            themeColor = Color(0xFFEF6C00),
            androidColor = android.graphics.Color.rgb(239, 108, 0)
        )
        "Thrips" -> PestInfo(
            name = "Thrips",
            scientificName = "Thrips parvispinus",
            symptoms = "Permukaan bawah daun berwarna keperakan lalu berubah kecokelatan, tepi daun menggulung melengkung ke atas seperti sendok.",
            solution = "Gunakan mulsa plastik perak untuk memantulkan cahaya, jaga kelembapan lahan, serta aplikasikan insektisida berbahan aktif Spinetoram atau Abamektin secara bergilir.",
            themeColor = Color(0xFF00838F),
            androidColor = android.graphics.Color.rgb(0, 131, 143)
        )
        "Ulat" -> PestInfo(
            name = "Ulat Grayak / Buah",
            scientificName = "Spodoptera litura / Helicoverpa armigera",
            symptoms = "Daun berlubang tidak beraturan hingga tersisa tulang daun, serta lubang gerekan pada bakal buah cabai yang menyebabkan busuk.",
            solution = "Kumpulkan dan musnahkan kelompok telur/ulat secara manual pada pagi atau sore hari, atau semprot insektisida berbahan aktif Emamektin Benzoat / Klorantraniliprol.",
            themeColor = Color(0xFFD32F2F),
            androidColor = android.graphics.Color.rgb(211, 47, 47)
        )
        else -> PestInfo(
            name = label,
            scientificName = "Hama Tanaman Cabai",
            symptoms = "Terdeteksi indikasi serangan hama pada bagian daun cabai.",
            solution = "Lakukan pemantauan rutin pada area tanaman yang terdeteksi dan pisahkan tanaman yang bergejala berat.",
            themeColor = Color(0xFFB71C1C),
            androidColor = android.graphics.Color.RED
        )
    }
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = Color(0xFFFAFAFA)
                ) {
                    ChiliPestDetectorScreen()
                }
            }
        }
    }
}

@Composable
fun ChiliPestDetectorScreen() {
    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()

    var resultBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var detectedList by remember { mutableStateOf<List<Detection>>(emptyList()) }
    var hasAnalyzed by remember { mutableStateOf(false) }
    var isProcessing by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf("Siap memindai daun cabai") }
    var confThreshold by remember { mutableFloatStateOf(0.40f) }
    val historyItems = remember { mutableStateListOf<ScanHistoryItem>() }

    // Urutan kelas sesuai dengan hasil training dataset Hama Cabai 2
    val labels = listOf("Kutu Daun", "Kutu Kebul", "Thrips", "Ulat")

    val ortEnv = remember { OrtEnvironment.getEnvironment() }
    var loadError by remember { mutableStateOf<String?>(null) }
    val ortSession = remember {
        try {
            val modelFile = File(context.cacheDir, "best.onnx")
            context.assets.open("best.onnx").use { input ->
                modelFile.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
            ortEnv.createSession(modelFile.absolutePath)
        } catch (e: Exception) {
            val size = File(context.cacheDir, "best.onnx").length()
            loadError = "Gagal memuat model ($size bytes): ${e.message}"
            null
        }
    }

    LaunchedEffect(loadError) {
        if (loadError != null) {
            statusText = loadError!!
        }
    }

    fun processImage(bitmap: Bitmap, source: String) {
        if (ortSession != null && !isProcessing) {
            val activeThreshold = confThreshold
            isProcessing = true
            statusText = "Menganalisis gambar dengan YOLOv8..."
            coroutineScope.launch {
                val (annotatedBitmap, detections) = withContext(Dispatchers.Default) {
                    runYoloInference(bitmap, ortEnv, ortSession, labels, activeThreshold)
                }
                resultBitmap = annotatedBitmap
                detectedList = detections
                hasAnalyzed = true
                isProcessing = false
                statusText = if (detections.isEmpty()) {
                    "Pemindaian selesai: Tidak ditemukan hama"
                } else {
                    "Pemindaian selesai: ${detections.size} titik serangan terdeteksi"
                }

                val timeStr = SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(Date())
                historyItems.add(
                    0,
                    ScanHistoryItem(
                        id = System.nanoTime(),
                        timestamp = timeStr,
                        source = source,
                        bitmap = annotatedBitmap,
                        detections = detections
                    )
                )
                if (historyItems.size > 15) {
                    historyItems.removeAt(historyItems.lastIndex)
                }
            }
        }
    }

    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        uri?.let {
            val originalBitmap = context.contentResolver.openInputStream(it)?.use { stream ->
                BitmapFactory.decodeStream(stream)
            }
            if (originalBitmap != null) {
                processImage(originalBitmap, "Galeri")
            }
        }
    }

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicturePreview()
    ) { bitmap: Bitmap? ->
        if (bitmap != null) {
            processImage(bitmap, "Kamera")
        }
    }

    val groupedDetections = remember(detectedList) {
        detectedList.groupBy { it.label }.map { (label, items) ->
            Triple(label, items.size, items.maxOf { it.score })
        }.sortedByDescending { it.third }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .navigationBarsPadding()
    ) {
        // Header Gradien Merah Modern
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(bottomStart = 24.dp, bottomEnd = 24.dp))
                .background(
                    brush = Brush.horizontalGradient(
                        colors = listOf(Color(0xFF8E0000), Color(0xFFD32F2F))
                    )
                )
                .statusBarsPadding()
                .padding(horizontal = 20.dp, vertical = 18.dp)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    modifier = Modifier
                        .size(44.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.2f)),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Default.Eco,
                        contentDescription = null,
                        tint = Color.White,
                        modifier = Modifier.size(26.dp)
                    )
                }
                Spacer(modifier = Modifier.width(14.dp))
                Column {
                    Text(
                        text = "Deteksi Hama Cabai",
                        fontSize = 20.sp,
                        fontWeight = FontWeight.Bold,
                        color = Color.White
                    )
                    Text(
                        text = "Sistem Identifikasi & Solusi Berbasis YOLOv8",
                        fontSize = 12.sp,
                        color = Color.White.copy(alpha = 0.85f)
                    )
                }
            }
        }

        // Konten Utama yang Bisa Di-scroll
        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            // Kartu Pratinjau Gambar
            Card(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(280.dp),
                shape = RoundedCornerShape(18.dp),
                elevation = CardDefaults.cardElevation(defaultElevation = 4.dp),
                colors = CardDefaults.cardColors(containerColor = Color.White)
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(Color(0xFFF3F4F6)),
                    contentAlignment = Alignment.Center
                ) {
                    if (resultBitmap != null) {
                        Image(
                            bitmap = resultBitmap!!.asImageBitmap(),
                            contentDescription = "Hasil Deteksi",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier.fillMaxSize()
                        )
                    } else {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            modifier = Modifier.padding(24.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Default.ImageSearch,
                                contentDescription = null,
                                tint = Color(0xFFBDBDBD),
                                modifier = Modifier.size(56.dp)
                            )
                            Spacer(modifier = Modifier.height(8.dp))
                            Text(
                                text = "Belum Ada Foto Daun Cabai",
                                fontWeight = FontWeight.SemiBold,
                                color = Color(0xFF757575),
                                fontSize = 15.sp
                            )
                            Text(
                                text = "Gunakan tombol Kamera atau Galeri di bawah untuk mulai memindai",
                                color = Color(0xFF9E9E9E),
                                fontSize = 12.sp,
                                textAlign = TextAlign.Center
                            )
                        }
                    }

                    if (isProcessing) {
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .background(Color.Black.copy(alpha = 0.45f)),
                            contentAlignment = Alignment.Center
                        ) {
                            CircularProgressIndicator(color = Color.White)
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            // Banner Status Singkat
            Surface(
                shape = RoundedCornerShape(20.dp),
                color = if (loadError != null) Color(0xFFFFEBEE) else Color(0xFFEEEEEE),
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    text = statusText,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium,
                    color = if (loadError != null) Color(0xFFC62828) else Color(0xFF424242),
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)
                )
            }

            Spacer(modifier = Modifier.height(12.dp))

            // Kartu Pengaturan Confidence Threshold
            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(14.dp),
                elevation = CardDefaults.cardElevation(defaultElevation = 2.dp),
                colors = CardDefaults.cardColors(containerColor = Color.White),
                border = BorderStroke(1.dp, Color(0xFFEEEEEE))
            ) {
                Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(
                                imageVector = Icons.Default.Tune,
                                contentDescription = null,
                                tint = Color(0xFFB71C1C),
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = "Ambang Keyakinan (Confidence)",
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = Color(0xFF212121)
                            )
                        }
                        Text(
                            text = "${(confThreshold * 100).roundToInt()}%",
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Bold,
                            color = Color(0xFFB71C1C)
                        )
                    }
                    Slider(
                        value = confThreshold,
                        onValueChange = { confThreshold = (it * 20).roundToInt() / 20f },
                        valueRange = 0.25f..0.85f,
                        enabled = !isProcessing,
                        colors = SliderDefaults.colors(
                            thumbColor = Color(0xFFB71C1C),
                            activeTrackColor = Color(0xFFD32F2F),
                            inactiveTrackColor = Color(0xFFFFCDD2)
                        )
                    )
                }
            }

            Spacer(modifier = Modifier.height(14.dp))

            // Kartu Hasil & Rekomendasi Penanganan
            if (hasAnalyzed && groupedDetections.isEmpty()) {
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(16.dp),
                    elevation = CardDefaults.cardElevation(defaultElevation = 2.dp),
                    colors = CardDefaults.cardColors(containerColor = Color(0xFFE8F5E9)),
                    border = BorderStroke(1.dp, Color(0xFFA5D6A7))
                ) {
                    Row(
                        modifier = Modifier.padding(16.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = Icons.Default.CheckCircle,
                            contentDescription = "Sehat",
                            tint = Color(0xFF2E7D32),
                            modifier = Modifier.size(32.dp)
                        )
                        Spacer(modifier = Modifier.width(12.dp))
                        Column {
                            Text(
                                text = "Tanaman Cabai Terlihat Sehat",
                                fontWeight = FontWeight.Bold,
                                fontSize = 16.sp,
                                color = Color(0xFF1B5E20)
                            )
                            Text(
                                text = "Tidak ditemukan serangan hama utama pada foto ini. Tetap lakukan penyiraman dan pemantauan rutin.",
                                fontSize = 13.sp,
                                color = Color(0xFF2E7D32),
                                lineHeight = 18.sp
                            )
                        }
                    }
                }
            } else {
                groupedDetections.forEach { (label, count, maxScore) ->
                    val info = getPestInfo(label)
                    PestRecommendationCard(
                        info = info,
                        count = count,
                        confidence = maxScore
                    )
                    Spacer(modifier = Modifier.height(12.dp))
                }
            }

            // Bagian Riwayat Pemindaian
            if (historyItems.isNotEmpty()) {
                Spacer(modifier = Modifier.height(6.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            imageVector = Icons.Default.History,
                            contentDescription = null,
                            tint = Color(0xFFB71C1C),
                            modifier = Modifier.size(20.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = "Riwayat Pemindaian (${historyItems.size})",
                            fontSize = 15.sp,
                            fontWeight = FontWeight.Bold,
                            color = Color(0xFF212121)
                        )
                    }
                    TextButton(
                        onClick = { historyItems.clear() },
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Default.DeleteOutline,
                            contentDescription = "Hapus Riwayat",
                            tint = Color(0xFFB71C1C),
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(modifier = Modifier.width(4.dp))
                        Text(
                            text = "Hapus",
                            fontSize = 12.sp,
                            color = Color(0xFFB71C1C),
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }

                Spacer(modifier = Modifier.height(6.dp))

                historyItems.forEach { item ->
                    val summary = if (item.detections.isEmpty()) {
                        "Sehat (Tidak ada hama)"
                    } else {
                        item.detections.groupBy { it.label }.entries.joinToString(", ") { (lbl, list) ->
                            "$lbl (${list.size}x, ${(list.maxOf { it.score } * 100).toInt()}%)"
                        }
                    }

                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 8.dp)
                            .clickable {
                                resultBitmap = item.bitmap
                                detectedList = item.detections
                                hasAnalyzed = true
                                statusText = if (item.detections.isEmpty()) {
                                    "Riwayat (${item.timestamp}): Tidak ditemukan hama"
                                } else {
                                    "Riwayat (${item.timestamp}): ${item.detections.size} titik serangan terdeteksi"
                                }
                            },
                        shape = RoundedCornerShape(12.dp),
                        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
                        colors = CardDefaults.cardColors(containerColor = Color.White),
                        border = BorderStroke(1.dp, Color(0xFFECEFF1))
                    ) {
                        Row(
                            modifier = Modifier.padding(10.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Image(
                                bitmap = item.bitmap.asImageBitmap(),
                                contentDescription = null,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .size(52.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(Color(0xFFEEEEEE))
                            )
                            Spacer(modifier = Modifier.width(12.dp))
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "${item.source} • ${item.timestamp}",
                                    fontSize = 11.sp,
                                    color = Color.Gray,
                                    fontWeight = FontWeight.Medium
                                )
                                Text(
                                    text = summary,
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = Color(0xFF212121),
                                    maxLines = 2
                                )
                            }
                        }
                    }
                }
            }
        }

        // Panel Tombol Bawah dengan Bayangan Halus
        Surface(
            shadowElevation = 8.dp,
            color = Color.White,
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Button(
                    onClick = { cameraLauncher.launch(null) },
                    enabled = ortSession != null && !isProcessing,
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFB71C1C)),
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(50.dp)
                ) {
                    Icon(
                        imageVector = Icons.Default.CameraAlt,
                        contentDescription = "Kamera",
                        tint = Color.White,
                        modifier = Modifier.size(20.dp)
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text("Kamera", color = Color.White, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                }

                OutlinedButton(
                    onClick = { galleryLauncher.launch("image/*") },
                    enabled = ortSession != null && !isProcessing,
                    shape = RoundedCornerShape(12.dp),
                    border = BorderStroke(1.5.dp, Color(0xFFB71C1C)),
                    modifier = Modifier
                        .weight(1f)
                        .height(50.dp)
                ) {
                    Icon(
                        imageVector = Icons.Default.PhotoLibrary,
                        contentDescription = "Galeri",
                        tint = Color(0xFFB71C1C),
                        modifier = Modifier.size(20.dp)
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text("Galeri", color = Color(0xFFB71C1C), fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                }
            }
        }
    }
}

@Composable
fun PestRecommendationCard(
    info: PestInfo,
    count: Int,
    confidence: Float
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        elevation = CardDefaults.cardElevation(defaultElevation = 3.dp),
        colors = CardDefaults.cardColors(containerColor = Color.White),
        border = BorderStroke(1.2.dp, info.themeColor.copy(alpha = 0.4f))
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        modifier = Modifier
                            .size(36.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(info.themeColor.copy(alpha = 0.12f)),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Default.BugReport,
                            contentDescription = null,
                            tint = info.themeColor,
                            modifier = Modifier.size(22.dp)
                        )
                    }
                    Spacer(modifier = Modifier.width(10.dp))
                    Column {
                        Text(
                            text = "${info.name} ($count titik)",
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Bold,
                            color = info.themeColor
                        )
                        Text(
                            text = info.scientificName,
                            fontSize = 12.sp,
                            fontStyle = FontStyle.Italic,
                            color = Color.Gray
                        )
                    }
                }
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = info.themeColor.copy(alpha = 0.12f)
                ) {
                    Text(
                        text = "${(confidence * 100).toInt()}%",
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Bold,
                        color = info.themeColor,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                    )
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            LinearProgressIndicator(
                progress = { confidence },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(RoundedCornerShape(4.dp)),
                color = info.themeColor,
                trackColor = info.themeColor.copy(alpha = 0.15f)
            )

            HorizontalDivider(
                modifier = Modifier.padding(vertical = 12.dp),
                color = Color(0xFFEEEEEE)
            )

            Text(
                text = "Gejala Serangan:",
                fontSize = 13.sp,
                fontWeight = FontWeight.Bold,
                color = Color(0xFF212121)
            )
            Text(
                text = info.symptoms,
                fontSize = 13.sp,
                color = Color(0xFF616161),
                lineHeight = 18.sp
            )

            Spacer(modifier = Modifier.height(8.dp))

            Text(
                text = "Rekomendasi Pengendalian:",
                fontSize = 13.sp,
                fontWeight = FontWeight.Bold,
                color = Color(0xFF1B5E20)
            )
            Text(
                text = info.solution,
                fontSize = 13.sp,
                color = Color(0xFF2E7D32),
                lineHeight = 18.sp
            )
        }
    }
}

@Suppress("UNCHECKED_CAST")
fun runYoloInference(
    bitmap: Bitmap,
    env: OrtEnvironment,
    session: OrtSession,
    labels: List<String>,
    confThreshold: Float
): Pair<Bitmap, List<Detection>> {
    val inputSize = 640
    val resized = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)

    val floatBuffer = FloatBuffer.allocate(1 * 3 * inputSize * inputSize)
    val pixels = IntArray(inputSize * inputSize)
    resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

    val area = inputSize * inputSize
    for (i in 0 until area) {
        val px = pixels[i]
        floatBuffer.put(i, ((px shr 16) and 0xFF) / 255.0f)           // R
        floatBuffer.put(area + i, ((px shr 8) and 0xFF) / 255.0f)     // G
        floatBuffer.put(2 * area + i, (px and 0xFF) / 255.0f)         // B
    }
    floatBuffer.rewind()

    val inputName = session.inputNames.iterator().next()
    val tensor = OnnxTensor.createTensor(env, floatBuffer, longArrayOf(1, 3, 640, 640))
    val results = session.run(mapOf(inputName to tensor))

    val output = (results[0].value as Array<Array<FloatArray>>)[0]
    val numChannels = output.size
    val numProposals = output[0].size
    val numClasses = numChannels - 4

    val rawDetections = mutableListOf<Detection>()

    for (i in 0 until numProposals) {
        var maxScore = 0f
        var classId = -1
        for (c in 0 until numClasses) {
            val score = output[4 + c][i]
            if (score > maxScore) {
                maxScore = score
                classId = c
            }
        }

        if (maxScore >= confThreshold && classId != -1) {
            val cx = output[0][i]
            val cy = output[1][i]
            val w = output[2][i]
            val h = output[3][i]

            val scaleX = bitmap.width.toFloat() / inputSize
            val scaleY = bitmap.height.toFloat() / inputSize

            val left = max(0f, (cx - w / 2f) * scaleX)
            val top = max(0f, (cy - h / 2f) * scaleY)
            val right = min(bitmap.width.toFloat(), (cx + w / 2f) * scaleX)
            val bottom = min(bitmap.height.toFloat(), (cy + h / 2f) * scaleY)

            val labelName = if (classId < labels.size) labels[classId] else "Class $classId"
            rawDetections.add(Detection(RectF(left, top, right, bottom), labelName, maxScore))
        }
    }

    val finalDetections = applyNMS(rawDetections, 0.45f)

    val mutableBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, true)
    val canvas = Canvas(mutableBitmap)
    val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = max(5f, bitmap.width / 140f)
    }
    val textBgPaint = Paint().apply {
        style = Paint.Style.FILL
    }
    val textPaint = Paint().apply {
        color = android.graphics.Color.WHITE
        textSize = max(32f, bitmap.width / 25f)
        typeface = Typeface.DEFAULT_BOLD
    }

    for (det in finalDetections) {
        val pestColor = getPestInfo(det.label).androidColor
        boxPaint.color = pestColor
        textBgPaint.color = pestColor

        canvas.drawRect(det.box, boxPaint)
        val caption = "${det.label} ${(det.score * 100).toInt()}%"
        val textWidth = textPaint.measureText(caption)
        val textHeight = textPaint.textSize
        canvas.drawRect(
            det.box.left,
            max(0f, det.box.top - textHeight - 10f),
            det.box.left + textWidth + 16f,
            det.box.top,
            textBgPaint
        )
        canvas.drawText(
            caption,
            det.box.left + 8f,
            max(textHeight, det.box.top - 8f),
            textPaint
        )
    }

    tensor.close()
    results.close()
    return Pair(mutableBitmap, finalDetections)
}

fun applyNMS(detections: List<Detection>, iouThreshold: Float): List<Detection> {
    val sorted = detections.sortedByDescending { it.score }.toMutableList()
    val selected = mutableListOf<Detection>()

    while (sorted.isNotEmpty()) {
        val best = sorted.removeAt(0)
        selected.add(best)
        val iterator = sorted.iterator()
        while (iterator.hasNext()) {
            val other = iterator.next()
            if (calculateIoU(best.box, other.box) > iouThreshold) {
                iterator.remove()
            }
        }
    }
    return selected
}

fun calculateIoU(a: RectF, b: RectF): Float {
    val interLeft = max(a.left, b.left)
    val interTop = max(a.top, b.top)
    val interRight = min(a.right, b.right)
    val interBottom = min(a.bottom, b.bottom)
    val interArea = max(0f, interRight - interLeft) * max(0f, interBottom - interTop)
    val areaA = (a.right - a.left) * (a.bottom - a.top)
    val areaB = (b.right - b.left) * (b.bottom - b.top)
    return if (areaA + areaB - interArea <= 0f) 0f else interArea / (areaA + areaB - interArea)
}