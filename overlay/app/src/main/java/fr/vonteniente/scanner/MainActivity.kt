package fr.vonteniente.scanner

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.Bitmap
import android.os.Bundle
import android.text.format.DateFormat
import android.text.format.Formatter
import android.util.LruCache
import android.view.LayoutInflater
import android.view.ViewGroup
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.PopupMenu
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.core.view.isVisible
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.snackbar.BaseTransientBottomBar
import com.google.android.material.snackbar.Snackbar
import com.google.mlkit.vision.documentscanner.GmsDocumentScannerOptions
import com.google.mlkit.vision.documentscanner.GmsDocumentScanning
import com.google.mlkit.vision.documentscanner.GmsDocumentScanningResult
import fr.vonteniente.scanner.databinding.ActivityMainBinding
import fr.vonteniente.scanner.databinding.ItemScanBinding
import kotlinx.coroutines.Dispatchers
import org.opencv.android.OpenCVLoader
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Date

class MainActivity : AppCompatActivity() {

    private lateinit var ui: ActivityMainBinding
    private lateinit var store: ScanStore
    private val adapter = ScanAdapter()
    private val thumbs = LruCache<String, Bitmap>(40)

    // Scanner Google : viseur en direct, capture automatique, recadrage,
    // filtres, suppression des ombres, des doigts et des taches.
    private val scanner by lazy {
        GmsDocumentScanning.getClient(
            GmsDocumentScannerOptions.Builder()
                .setScannerMode(GmsDocumentScannerOptions.SCANNER_MODE_FULL)
                .setGalleryImportAllowed(true)
                .setResultFormats(GmsDocumentScannerOptions.RESULT_FORMAT_JPEG)
                .build()
        )
    }

    private val prefs by lazy { getSharedPreferences("reglages", MODE_PRIVATE) }

    /** Pages de la prise de vue guidée (déjà sans ombre) -> PDF. */
    private val guidedLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode != Activity.RESULT_OK) return@registerForActivityResult
        val paths = result.data?.getStringArrayListExtra(CaptureActivity.EXTRA_PAGES)
        if (paths.isNullOrEmpty()) return@registerForActivityResult
        buildPdf(paths.map { android.net.Uri.fromFile(File(it)) }, shadows = false) {
            paths.forEach { File(it).delete() }
        }
    }

    private val scanLauncher = registerForActivityResult(
        ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        if (result.resultCode != Activity.RESULT_OK) return@registerForActivityResult
        val pages = GmsDocumentScanningResult.fromActivityResultIntent(result.data)?.pages
            ?.map { it.imageUri }
        if (pages.isNullOrEmpty()) return@registerForActivityResult
        buildPdf(pages, shadows = ui.shadows.isChecked) {}
    }

    private fun buildPdf(pages: List<android.net.Uri>, shadows: Boolean, cleanup: () -> Unit) {
        val straighten = ui.straighten.isChecked
        lifecycleScope.launch {
            ui.progress.isVisible = true
            ui.scan.isEnabled = false
            ui.count.text = if (straighten || shadows) "Nettoyage des pages…" else "Création du PDF…"
            val (file, inDownloads) = try {
                withContext(Dispatchers.Default) {
                    val f = store.savePages(pages, straighten, shadows) { i ->
                        if (pages.size > 1) runOnUiThread { ui.count.text = "Page ${i + 1} sur ${pages.size}…" }
                    }
                    cleanup()
                    f to store.saveToDownloads(f)
                }
            } finally {
                ui.progress.isVisible = false
                ui.scan.isEnabled = true
            }
            refresh()
            val msg = if (inDownloads) "${file.nameWithoutExtension} · copie dans Téléchargements/Scanner"
                      else file.nameWithoutExtension
            Snackbar.make(ui.root, msg, Snackbar.LENGTH_LONG)
                .setAction(R.string.open) { open(file) }
                .setAnchorView(ui.scan)
                .show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = ActivityMainBinding.inflate(layoutInflater)
        setContentView(ui.root)
        store = ScanStore(this)

        ui.list.layoutManager = LinearLayoutManager(this)
        ui.list.adapter = adapter
        ui.list.addOnScrollListener(object : RecyclerView.OnScrollListener() {
            override fun onScrolled(rv: RecyclerView, dx: Int, dy: Int) {
                if (dy > 6) ui.scan.shrink() else if (dy < -6) ui.scan.extend()
            }
        })
        ui.scan.setOnClickListener { startScan() }
        ui.google.setOnClickListener { guidedLauncher.launch(Intent(this, CaptureActivity::class.java)) }
        ui.straighten.isChecked = prefs.getBoolean("redresser", true)
        ui.straighten.setOnCheckedChangeListener { _, on -> prefs.edit().putBoolean("redresser", on).apply() }
        ui.shadows.isChecked = prefs.getBoolean("ombres", true)
        ui.shadows.setOnCheckedChangeListener { _, on -> prefs.edit().putBoolean("ombres", on).apply() }
        OpenCVLoader.initLocal()
        refresh()
    }

    private fun startScan() {
        scanner.getStartScanIntent(this)
            .addOnSuccessListener { sender ->
                scanLauncher.launch(IntentSenderRequest.Builder(sender).build())
            }
            .addOnFailureListener {
                Snackbar.make(ui.root, R.string.scanner_error, Snackbar.LENGTH_LONG)
                    .setAnchorView(ui.scan).show()
            }
    }

    private fun refresh() {
        lifecycleScope.launch {
            val scans = withContext(Dispatchers.IO) { store.list() }
            adapter.submit(scans)
            ui.empty.isVisible = scans.isEmpty()
            val n = scans.size
            ui.count.text = when (n) {
                0 -> "Scannez vos papiers en PDF"
                1 -> "1 document"
                else -> "$n documents"
            }
        }
    }

    private fun uriFor(file: File) =
        FileProvider.getUriForFile(this, "$packageName.files", file)

    private fun open(file: File) {
        val intent = Intent(Intent.ACTION_VIEW)
            .setDataAndType(uriFor(file), "application/pdf")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try { startActivity(intent) } catch (e: ActivityNotFoundException) {
            Snackbar.make(ui.root, R.string.no_viewer, Snackbar.LENGTH_LONG).setAnchorView(ui.scan).show()
        }
    }

    private fun share(file: File) {
        val intent = Intent(Intent.ACTION_SEND)
            .setType("application/pdf")
            .putExtra(Intent.EXTRA_STREAM, uriFor(file))
            .putExtra(Intent.EXTRA_SUBJECT, file.nameWithoutExtension)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(intent, getString(R.string.share)))
    }

    private fun rename(scan: Scan) {
        val input = EditText(this).apply {
            setText(scan.name)
            setSelectAllOnFocus(true)
            isSingleLine = true
        }
        val box = FrameLayout(this).apply {
            val pad = (20 * resources.displayMetrics.density).toInt()
            setPadding(pad, pad / 2, pad, 0)
            addView(input)
        }
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.rename)
            .setView(box)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(R.string.ok) { _, _ ->
                store.rename(scan.file, input.text.toString())
                refresh()
            }
            .show()
        input.requestFocus()
    }

    private fun delete(scan: Scan) {
        // Mise à la corbeille, effacement définitif quand le message disparaît.
        val trash = File(store.dir, scan.file.name + ".trash")
        if (!scan.file.renameTo(trash)) return
        refresh()
        Snackbar.make(ui.root, R.string.deleted, Snackbar.LENGTH_LONG)
            .setAnchorView(ui.scan)
            .setAction(R.string.undo) { trash.renameTo(scan.file); refresh() }
            .addCallback(object : Snackbar.Callback() {
                override fun onDismissed(bar: Snackbar?, event: Int) {
                    if (event != BaseTransientBottomBar.BaseCallback.DISMISS_EVENT_ACTION) trash.delete()
                }
            })
            .show()
    }

    private fun saveToDownloads(scan: Scan) {
        lifecycleScope.launch {
            val ok = withContext(Dispatchers.IO) { store.saveToDownloads(scan.file) }
            if (ok) Snackbar.make(ui.root, R.string.saved_downloads, Snackbar.LENGTH_SHORT).setAnchorView(ui.scan).show()
            else share(scan.file)
        }
    }

    private fun showMenu(anchor: android.view.View, scan: Scan) {
        PopupMenu(this, anchor).apply {
            menu.add(0, 1, 0, R.string.share)
            menu.add(0, 2, 1, R.string.rename)
            menu.add(0, 3, 2, R.string.save_downloads)
            menu.add(0, 4, 3, R.string.delete)
            setOnMenuItemClickListener {
                when (it.itemId) {
                    1 -> share(scan.file)
                    2 -> rename(scan)
                    3 -> saveToDownloads(scan)
                    4 -> delete(scan)
                }
                true
            }
        }.show()
    }

    inner class ScanAdapter : RecyclerView.Adapter<ScanAdapter.Holder>() {
        private var items: List<Scan> = emptyList()

        fun submit(list: List<Scan>) { items = list; notifyDataSetChanged() }

        inner class Holder(val b: ItemScanBinding) : RecyclerView.ViewHolder(b.root)

        override fun getItemCount() = items.size

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int) =
            Holder(ItemScanBinding.inflate(LayoutInflater.from(parent.context), parent, false))

        override fun onBindViewHolder(h: Holder, position: Int) {
            val scan = items[position]
            val ctx = h.itemView.context
            h.b.name.text = scan.name
            val date = Date(scan.file.lastModified())
            val pages = if (scan.pages > 1) "${scan.pages} pages" else "1 page"
            h.b.details.text = "$pages · ${DateFormat.getMediumDateFormat(ctx).format(date)} · " +
                Formatter.formatShortFileSize(ctx, scan.file.length())
            h.itemView.setOnClickListener { open(scan.file) }
            h.itemView.setOnLongClickListener { showMenu(h.b.more, scan); true }
            h.b.more.setOnClickListener { showMenu(it, scan) }

            val key = scan.file.path + scan.file.lastModified()
            h.b.thumb.tag = key
            val cached = thumbs.get(key)
            if (cached != null) { h.b.thumb.setImageBitmap(cached); return }
            h.b.thumb.setImageDrawable(null)
            lifecycleScope.launch {
                val bmp = withContext(Dispatchers.IO) { store.thumbnail(scan.file, 192) } ?: return@launch
                thumbs.put(key, bmp)
                if (h.b.thumb.tag == key) h.b.thumb.setImageBitmap(bmp)
            }
        }
    }
}
