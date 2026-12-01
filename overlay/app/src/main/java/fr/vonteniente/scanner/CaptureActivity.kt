package fr.vonteniente.scanner

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.view.View
import android.view.WindowManager
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import fr.vonteniente.scanner.databinding.ActivityCaptureBinding
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfInt
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max

/**
 * Prise de vue guidée :
 * 1. la feuille est détectée en direct ;
 * 2. photo automatique dès que l'image est stable ;
 * 3. chaque zone de la page est notée (ombre, reflet) ;
 * 4. tant qu'il reste des zones ratées, on demande de tourner autour de la feuille
 *    et on reprend une photo à chaque nouveau point de vue ;
 * 5. quand toutes les zones sont bonnes, les photos sont assemblées et la page est validée.
 */
class CaptureActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_PAGES = "pages"
        private const val MAX_SHOTS = 6
    }

    private lateinit var ui: ActivityCaptureBinding
    private val analysisExec = Executors.newSingleThreadExecutor()
    private val procExec = Executors.newSingleThreadExecutor()
    private var capture: ImageCapture? = null

    // état (fil de traitement)
    private val pages = ArrayList<Mat>()
    private val notes = ArrayList<FloatArray>()
    @Volatile private var coverage: FloatArray? = null
    @Volatile private var shots = 0
    @Volatile private var paused = false
    private val busy = AtomicBoolean(false)

    // état (fil d'analyse)
    private var prevQuad: Array<Point>? = null
    private var lastShotQuad: Array<Point>? = null
    private var lastShotTime = 0L
    private var stable = 0
    @Volatile private var lastQuad: Array<Point>? = null
    @Volatile private var analysisW = 480
    @Volatile private var analysisH = 640

    private val saved = ArrayList<String>()

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera() else { hint(getString(R.string.cap_allow_camera), ""); }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = ActivityCaptureBinding.inflate(layoutInflater)
        setContentView(ui.root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        OpenCVLoader.initLocal()

        ui.close.setOnClickListener { leave() }
        ui.finish.setOnClickListener { leave() }
        ui.next.setOnClickListener { resetForNewPage() }
        ui.retake.setOnClickListener {
            saved.removeLastOrNull()?.let { File(it).delete() }
            resetForNewPage()
        }
        ui.shutter.setOnClickListener {
            val q = lastQuad
            if (q == null) hint(getString(R.string.cap_no_sheet), getString(R.string.cap_no_sheet_sub))
            else if (!busy.get()) shoot(q)
        }
        ui.validate.setOnClickListener {
            if (shots > 0 && busy.compareAndSet(false, true)) procExec.execute { finishPage() }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else askCamera.launch(Manifest.permission.CAMERA)
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExec.shutdown()
        procExec.execute { pages.forEach { it.release() }; pages.clear() }
        procExec.shutdown()
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() { leave() }

    private fun leave() {
        if (saved.isEmpty()) setResult(RESULT_CANCELED)
        else setResult(RESULT_OK, Intent().putStringArrayListExtra(EXTRA_PAGES, saved))
        finish()
    }

    // ---------- caméra ----------

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val ratio = AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
            val preview = Preview.Builder()
                .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(ratio).build())
                .build().also { it.setSurfaceProvider(ui.preview.surfaceProvider) }
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(ResolutionSelector.Builder()
                    .setAspectRatioStrategy(ratio)
                    .setResolutionStrategy(ResolutionStrategy(android.util.Size(640, 480),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                    .build())
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            analysis.setAnalyzer(analysisExec) { img ->
                try { analyze(img) } catch (e: Throwable) { } finally { img.close() }
            }
            val cap = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(ratio).build())
                .build()
            capture = cap
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis, cap)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun grayOf(img: ImageProxy): Mat {
        val plane = img.planes[0]
        val w = img.width; val h = img.height
        val buf = plane.buffer; val rs = plane.rowStride
        val data = ByteArray(w * h)
        if (rs == w) { buf.rewind(); buf.get(data, 0, w * h) }
        else for (r in 0 until h) { buf.position(r * rs); buf.get(data, r * w, w) }
        val m = Mat(h, w, CvType.CV_8UC1); m.put(0, 0, data)
        return rotate(m, img.imageInfo.rotationDegrees)
    }

    private fun rotate(m: Mat, deg: Int): Mat {
        val code = when (deg) {
            90 -> Core.ROTATE_90_CLOCKWISE
            180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_COUNTERCLOCKWISE
            else -> return m
        }
        val r = Mat(); Core.rotate(m, r, code); m.release(); return r
    }

    // ---------- analyse en direct ----------

    private fun analyze(img: ImageProxy) {
        if (paused) return
        val gray = grayOf(img)
        val w = gray.cols(); val h = gray.rows()
        analysisW = w; analysisH = h
        val q = DocVision.detect(gray)?.takeIf { DocVision.plausible(it, gray.cols(), gray.rows()) }
        val sharp = DocVision.sharpness(gray)
        gray.release()
        lastQuad = q
        ui.overlay.quad = q?.let { toView(it, w, h) }
        if (q == null) {
            stable = 0; ui.overlay.ready = false
            if (!busy.get()) hint(getString(if (shots == 0) R.string.cap_frame else R.string.cap_keep_in), guidance())
            return
        }
        val p = prevQuad; prevQuad = q
        stable = if (p != null && DocVision.moved(p, q, w) < 0.012) stable + 1 else 0
        val ready = stable >= 5 && sharp > 40
        ui.overlay.ready = ready
        if (busy.get()) return

        val now = System.currentTimeMillis()
        val newView = lastShotQuad?.let { DocVision.moved(it, q, w) > 0.06 } ?: true
        if (ready && (shots == 0 || newView || now - lastShotTime > 3500)) {
            lastShotQuad = q
            shoot(q)
        } else if (shots == 0) {
            hint(getString(if (ready) R.string.cap_photo else R.string.cap_hold), getString(R.string.cap_auto))
        } else {
            hint(getString(if (newView) R.string.cap_hold else R.string.cap_turn), guidance())
        }
    }

    private fun toView(q: Array<Point>, w: Int, h: Int): FloatArray {
        val vw = ui.preview.width.toFloat(); val vh = ui.preview.height.toFloat()
        val s = max(vw / w, vh / h)
        val dx = (vw - w * s) / 2; val dy = (vh - h * s) / 2
        return FloatArray(8) { i -> if (i % 2 == 0) (q[i / 2].x * s + dx).toFloat() else (q[i / 2].y * s + dy).toFloat() }
    }

    private fun guidance(): String {
        val cov = coverage ?: return ""
        val bad = cov.indices.filter { cov[it] < DocVision.GOOD }
        val good = cov.size - bad.size
        if (bad.isEmpty()) return getString(R.string.cap_all_good)
        val r = bad.map { it / DocVision.COLS }.average(); val c = bad.map { it % DocVision.COLS }.average()
        val vert = getString(when { r < DocVision.ROWS / 3.0 -> R.string.pos_top; r > DocVision.ROWS * 2 / 3.0 -> R.string.pos_bottom; else -> R.string.pos_middle })
        val hor = when { c < DocVision.COLS / 3.0 -> getString(R.string.pos_left); c > DocVision.COLS * 2 / 3.0 -> getString(R.string.pos_right); else -> "" }
        return getString(R.string.cap_guidance, vert + hor, good, cov.size, shots, MAX_SHOTS)
    }

    private fun hint(main: String, sub: String) = runOnUiThread {
        ui.hint.text = main; ui.sub.text = sub
    }

    // ---------- photo ----------

    private fun shoot(q: Array<Point>) {
        val cap = capture ?: return
        if (!busy.compareAndSet(false, true)) return
        hint(getString(R.string.cap_photo), getString(R.string.cap_hold_short))
        val aw = analysisW
        cap.takePicture(procExec, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                try {
                    val rot = image.imageInfo.rotationDegrees
                    val buf = image.planes[0].buffer
                    val bytes = ByteArray(buf.remaining()); buf.get(bytes)
                    image.close()
                    process(bytes, rot, q, aw)
                } catch (e: Throwable) {
                    busy.set(false)
                    hint(getString(R.string.cap_failed), getString(R.string.cap_retry))
                }
            }
            override fun onError(exc: ImageCaptureException) {
                busy.set(false)
                hint(getString(R.string.cap_failed), getString(R.string.cap_retry))
            }
        })
    }

    /** Fil de traitement : redresse la photo, note ses zones, décide de la suite. */
    private fun process(bytes: ByteArray, rot: Int, analysisQuad: Array<Point>, aw: Int) {
        saveRaw(bytes)
        val bgr = Imgcodecs.imdecode(MatOfByte(*bytes), Imgcodecs.IMREAD_COLOR or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
        val rotated = rotate(bgr, rot)
        val rgb = Mat(); Imgproc.cvtColor(rotated, rgb, Imgproc.COLOR_BGR2RGB); rotated.release()
        val fw = rgb.cols(); val fh = rgb.rows()

        // contour précis sur la photo en haute définition (sinon : celui de l'aperçu, mis à l'échelle)
        val k = 900.0 / max(fw, fh)
        val small = Mat(); Imgproc.resize(rgb, small, Size(fw * k, fh * k), 0.0, 0.0, Imgproc.INTER_AREA)
        val g = Mat(); Imgproc.cvtColor(small, g, Imgproc.COLOR_RGB2GRAY); small.release()
        val found = DocVision.detect(g); g.release()
        val fromPreview = analysisQuad.map { Point(it.x * fw / aw, it.y * fw / aw) }.toTypedArray()
        val hd = found?.map { Point(it.x / k, it.y / k) }?.toTypedArray()
        // le contour HD n'est retenu que s'il est plausible et proche de celui de l'aperçu (stable)
        val quad = when {
            hd != null && DocVision.plausible(hd, fw, fh) && DocVision.moved(hd, fromPreview, fw) < 0.05 -> hd
            DocVision.plausible(fromPreview, fw, fh) -> fromPreview
            else -> null
        }
        if (quad == null) {
            rgb.release()
            hint(getString(R.string.cap_bad_sheet), getString(R.string.cap_bad_sheet_sub))
            busy.set(false)
            return
        }

        val page = DocVision.warp(rgb, quad, 2400, pages.firstOrNull()?.size())
        rgb.release()
        val note = DocVision.zones(page)
        pages.add(page); notes.add(note)
        val cov = coverage?.let { old -> FloatArray(old.size) { max(old[it], note[it]) } } ?: note
        coverage = cov
        shots = pages.size
        lastShotTime = System.currentTimeMillis()
        runOnUiThread { ui.overlay.coverage = cov; ui.validate.isEnabled = true }

        if (cov.all { it >= DocVision.GOOD } || shots >= MAX_SHOTS) {
            finishPage()
        } else {
            if (shots == 1) hint(getString(R.string.cap_turn), guidance())
            busy.set(false)
        }
    }

    /** Garde la photo brute (Téléchargements/Scanner/Photos brutes) pour régler l'appli sur de vrais cas. */
    private fun saveRaw(bytes: ByteArray) {
        if (android.os.Build.VERSION.SDK_INT < android.os.Build.VERSION_CODES.Q) return
        try {
            val name = "brute_" + java.text.SimpleDateFormat("yyyyMMdd_HHmmss_SSS", java.util.Locale.FRANCE).format(java.util.Date()) + ".jpg"
            val values = android.content.ContentValues().apply {
                put(android.provider.MediaStore.Downloads.DISPLAY_NAME, name)
                put(android.provider.MediaStore.Downloads.MIME_TYPE, "image/jpeg")
                put(android.provider.MediaStore.Downloads.RELATIVE_PATH, android.os.Environment.DIRECTORY_DOWNLOADS + "/Scanner/Photos brutes")
            }
            val uri = contentResolver.insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: return
            contentResolver.openOutputStream(uri)?.use { it.write(bytes) }
        } catch (e: Exception) { }
    }

    /** Fil de traitement : assemble les photos, enregistre la page, affiche le résultat. */
    private fun finishPage() {
        paused = true
        hint(getString(R.string.cap_assembling), resources.getQuantityString(R.plurals.cap_photos, pages.size, pages.size))
        try {
            val fused = DocVision.fuse(pages, notes)
            val bgr = Mat(); Imgproc.cvtColor(fused, bgr, Imgproc.COLOR_RGB2BGR)
            val file = File(cacheDir, "page_${System.currentTimeMillis()}.jpg")
            Imgcodecs.imwrite(file.absolutePath, bgr, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 92))
            bgr.release()
            saved.add(file.absolutePath)
            // aperçu
            val pk = 1200.0 / max(fused.cols(), fused.rows())
            val prev = Mat(); Imgproc.resize(fused, prev, Size(fused.cols() * pk, fused.rows() * pk), 0.0, 0.0, Imgproc.INTER_AREA)
            fused.release()
            val rgba = Mat(); Imgproc.cvtColor(prev, rgba, Imgproc.COLOR_RGB2RGBA); prev.release()
            val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(rgba, bmp); rgba.release()
            val n = shots
            runOnUiThread {
                ui.result.setImageBitmap(bmp); ui.result.visibility = View.VISIBLE
                ui.overlay.quad = null; ui.overlay.coverage = null
                ui.live.visibility = View.GONE; ui.done.visibility = View.VISIBLE
                ui.hint.text = getString(R.string.cap_page_done, saved.size)
                ui.sub.text = if (n > 1) getString(R.string.cap_merged, n) else getString(R.string.cap_single)
            }
        } catch (e: Throwable) {
            paused = false
            hint(getString(R.string.cap_merge_failed), getString(R.string.cap_redo))
        } finally {
            pages.forEach { it.release() }; pages.clear(); notes.clear()
            busy.set(false)
        }
    }

    private fun resetForNewPage() {
        procExec.execute {
            pages.forEach { it.release() }; pages.clear(); notes.clear()
            coverage = null; shots = 0
        }
        lastShotQuad = null; prevQuad = null; stable = 0
        ui.result.visibility = View.GONE; ui.result.setImageDrawable(null)
        ui.done.visibility = View.GONE; ui.live.visibility = View.VISIBLE
        ui.validate.isEnabled = false
        ui.overlay.coverage = null
        hint(getString(R.string.cap_frame), getString(R.string.cap_page_n, saved.size + 1))
        paused = false
    }
}
