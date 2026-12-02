package fr.vonteniente.scanner

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.util.LruCache
import android.view.LayoutInflater
import android.view.ViewGroup
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.core.view.isVisible
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.snackbar.Snackbar
import com.google.mlkit.vision.documentscanner.GmsDocumentScanningResult
import fr.vonteniente.scanner.databinding.ActivityViewerBinding
import fr.vonteniente.scanner.databinding.ItemPageBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.min

/**
 * Lecteur intégré : toutes les pages d'un document, l'une sous l'autre, qu'on fait défiler.
 * Permet d'ajouter des pages à la fin du document.
 */
class ViewerActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_FILE = "file"
        const val EXTRA_ADD = "add"      // lance tout de suite l'ajout de pages
    }

    private lateinit var ui: ActivityViewerBinding
    private lateinit var file: File
    private lateinit var store: ScanStore
    private val prefs by lazy { getSharedPreferences("reglages", MODE_PRIVATE) }

    // PdfRenderer n'accepte qu'une page ouverte à la fois : tout passe par un seul fil.
    private val renderExec = Executors.newSingleThreadExecutor()
    private var fd: ParcelFileDescriptor? = null
    private var renderer: PdfRenderer? = null
    private var sizes: List<Pair<Int, Int>> = emptyList()     // largeur, hauteur de chaque page (points)
    private var generation = 0                                 // change à chaque réouverture du fichier
    private val cache = object : LruCache<Int, Bitmap>((Runtime.getRuntime().maxMemory() / 8).toInt()) {
        override fun sizeOf(key: Int, value: Bitmap) = value.byteCount
    }
    private val adapter = PageAdapter()

    private val addLauncher = registerForActivityResult(
        ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        if (result.resultCode != Activity.RESULT_OK) return@registerForActivityResult
        val pages = GmsDocumentScanningResult.fromActivityResultIntent(result.data)?.pages?.map { it.imageUri }
        if (pages.isNullOrEmpty()) return@registerForActivityResult
        append(pages)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = ActivityViewerBinding.inflate(layoutInflater)
        setContentView(ui.root)
        store = ScanStore(this)
        file = File(intent.getStringExtra(EXTRA_FILE) ?: run { finish(); return })
        ui.title.text = file.nameWithoutExtension

        ui.pages.layoutManager = LinearLayoutManager(this)
        ui.pages.adapter = adapter
        ui.pages.addOnScrollListener(object : RecyclerView.OnScrollListener() {
            override fun onScrolled(rv: RecyclerView, dx: Int, dy: Int) = updateCounter()
        })
        ui.back.setOnClickListener { finish() }
        ui.share.setOnClickListener { share() }
        ui.openWith.setOnClickListener { openWith() }
        ui.add.setOnClickListener { startAdd() }

        reopen()
        if (savedInstanceState == null && intent.getBooleanExtra(EXTRA_ADD, false)) startAdd()
    }

    override fun onDestroy() {
        super.onDestroy()
        renderExec.execute { closeRenderer() }
        renderExec.shutdown()
        cache.evictAll()
    }

    // ---------- fichier

    private fun reopen() {
        val gen = ++generation
        cache.evictAll()
        renderExec.execute {
            closeRenderer()
            val list = ArrayList<Pair<Int, Int>>()
            try {
                fd = ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
                renderer = PdfRenderer(fd!!).also { r ->
                    for (i in 0 until r.pageCount) r.openPage(i).use { list.add(it.width to it.height) }
                }
            } catch (e: Exception) {
                closeRenderer()
            }
            runOnUiThread {
                if (gen != generation || isDestroyed) return@runOnUiThread
                sizes = list
                adapter.notifyDataSetChanged()
                updateCounter()
            }
        }
    }

    private fun closeRenderer() {
        try { renderer?.close() } catch (_: Exception) { }
        try { fd?.close() } catch (_: Exception) { }
        renderer = null; fd = null
    }

    private fun updateCounter() {
        val total = sizes.size
        if (total == 0) { ui.counter.isVisible = false; return }
        val lm = ui.pages.layoutManager as LinearLayoutManager
        val first = lm.findFirstVisibleItemPosition().coerceAtLeast(0)
        val last = lm.findLastCompletelyVisibleItemPosition()
        val current = if (last == total - 1) total else first + 1
        ui.counter.isVisible = true
        ui.counter.text = getString(R.string.page_of, current, total)
    }

    // ---------- ajout de pages

    private fun startAdd() {
        Scanners.client().getStartScanIntent(this)
            .addOnSuccessListener { addLauncher.launch(IntentSenderRequest.Builder(it).build()) }
            .addOnFailureListener {
                Snackbar.make(ui.root, R.string.scanner_error, Snackbar.LENGTH_LONG).setAnchorView(ui.add).show()
            }
    }

    private fun append(pages: List<android.net.Uri>) {
        val straighten = prefs.getBoolean("redresser", true)
        val shadows = prefs.getBoolean("ombres", true)
        val before = sizes.size
        lifecycleScope.launch {
            ui.busy.isVisible = true
            ui.add.isEnabled = false
            ui.add.setText(R.string.adding_pages)
            val ok = try {
                withContext(Dispatchers.Default) {
                    // le fichier va être remplacé : on ferme d'abord le lecteur
                    withContext(Dispatchers.IO) { renderExec.submit { closeRenderer() }.get() }
                    store.appendPages(file, pages, straighten, shadows)
                }
                true
            } catch (e: Exception) {
                false
            } finally {
                ui.busy.isVisible = false
                ui.add.isEnabled = true
                ui.add.setText(R.string.add_pages)
            }
            reopen()
            if (ok) {
                ui.pages.postDelayed({ ui.pages.smoothScrollToPosition(before) }, 300)
                Snackbar.make(ui.root, resources.getQuantityString(R.plurals.pages_added, pages.size, pages.size),
                    Snackbar.LENGTH_SHORT).setAnchorView(ui.add).show()
            } else {
                Snackbar.make(ui.root, R.string.add_failed, Snackbar.LENGTH_LONG).setAnchorView(ui.add).show()
            }
        }
    }

    // ---------- partage

    private fun uri() = FileProvider.getUriForFile(this, "$packageName.files", file)

    private fun share() {
        val intent = Intent(Intent.ACTION_SEND)
            .setType("application/pdf")
            .putExtra(Intent.EXTRA_STREAM, uri())
            .putExtra(Intent.EXTRA_SUBJECT, file.nameWithoutExtension)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(intent, getString(R.string.share)))
    }

    private fun openWith() {
        val intent = Intent(Intent.ACTION_VIEW)
            .setDataAndType(uri(), "application/pdf")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try { startActivity(Intent.createChooser(intent, getString(R.string.open_with))) }
        catch (e: ActivityNotFoundException) {
            Snackbar.make(ui.root, R.string.no_viewer, Snackbar.LENGTH_LONG).setAnchorView(ui.add).show()
        }
    }

    // ---------- pages

    inner class PageAdapter : RecyclerView.Adapter<PageAdapter.Holder>() {
        inner class Holder(val b: ItemPageBinding) : RecyclerView.ViewHolder(b.root) { var page = -1 }

        override fun getItemCount() = sizes.size

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int) =
            Holder(ItemPageBinding.inflate(LayoutInflater.from(parent.context), parent, false))

        override fun onBindViewHolder(h: Holder, position: Int) {
            h.page = position
            val (pw, ph) = sizes[position]
            val avail = ui.pages.width - ui.pages.paddingLeft - ui.pages.paddingRight
            val w = if (avail > 0) avail else resources.displayMetrics.widthPixels
            h.b.image.layoutParams = h.b.image.layoutParams.apply { height = (w.toLong() * ph / pw).toInt() }
            h.b.number.text = (position + 1).toString()
            val cached = cache.get(position)
            if (cached != null) { h.b.image.setImageBitmap(cached); return }
            h.b.image.setImageDrawable(null)
            val gen = generation
            // un peu plus que la largeur de l'écran : texte net
            val target = min((w * 1.4f).toInt(), 2000)
            renderExec.execute {
                val r = renderer ?: return@execute
                if (gen != generation) return@execute
                val bmp = try {
                    r.openPage(position).use { page ->
                        Bitmap.createBitmap(target, (target.toLong() * page.height / page.width).toInt().coerceAtLeast(1),
                            Bitmap.Config.ARGB_8888).also {
                            it.eraseColor(Color.WHITE)
                            page.render(it, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
                        }
                    }
                } catch (e: Exception) { return@execute }
                runOnUiThread {
                    if (gen != generation || isDestroyed) return@runOnUiThread
                    cache.put(position, bmp)
                    if (h.page == position) h.b.image.setImageBitmap(bmp)
                }
            }
        }
    }
}
