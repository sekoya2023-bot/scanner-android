package fr.vonteniente.scanner

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class Scan(val file: File, val pages: Int) {
    val name: String get() = file.nameWithoutExtension
}

/** Les PDF sont rangés dans le stockage privé de l'appli (dossier « scans »). */
class ScanStore(private val context: Context) {

    val dir: File = File(context.filesDir, "scans").apply { mkdirs() }

    fun list(): List<Scan> =
        (dir.listFiles { f -> f.extension == "pdf" } ?: emptyArray())
            .sortedByDescending { it.lastModified() }
            .map { Scan(it, pageCount(it)) }

    /** Copie le PDF renvoyé par le scanner Google dans nos documents. */
    fun importPdf(source: Uri): File {
        val stamp = SimpleDateFormat("dd-MM-yyyy HH'h'mm", Locale.FRANCE).format(Date())
        val target = unique("Scan $stamp")
        context.contentResolver.openInputStream(source)!!.use { input ->
            target.outputStream().use { input.copyTo(it) }
        }
        return target
    }

    /**
     * Construit le PDF à partir des pages JPEG du scanner Google,
     * en redressant les lignes courbées si [straighten] est vrai.
     */
    fun savePages(pages: List<Uri>, straighten: Boolean, removeShadows: Boolean, onPage: (Int) -> Unit = {}): File {
        val stamp = SimpleDateFormat("dd-MM-yyyy HH'h'mm", Locale.FRANCE).format(Date())
        val target = unique("Scan $stamp")
        PdfWriter(target).use { pdf ->
            pages.forEachIndexed { i, uri ->
                onPage(i)
                addProcessed(pdf, uri, straighten, removeShadows)
            }
        }
        return target
    }

    /**
     * Ajoute des pages à la fin d'un document existant. Les pages déjà présentes sont recopiées
     * sans recompression ; le fichier n'est remplacé qu'une fois le nouveau PDF complet.
     */
    fun appendPages(file: File, pages: List<Uri>, straighten: Boolean, removeShadows: Boolean, onPage: (Int) -> Unit = {}) {
        val tmp = File(dir, file.name + ".tmp")
        try {
            PdfWriter(tmp).use { pdf ->
                val old = PdfWriter.readJpegs(file)
                if (old != null && old.size == pageCount(file)) old.forEach { (jpg, w, h) -> pdf.addJpeg(jpg, w, h) }
                else renderPages(file) { pdf.addPage(it) }          // PDF venu d'ailleurs
                pages.forEachIndexed { i, uri ->
                    onPage(i)
                    addProcessed(pdf, uri, straighten, removeShadows)
                }
            }
            if (!tmp.renameTo(file)) { file.delete(); tmp.renameTo(file) }
        } finally {
            tmp.delete()
        }
    }

    /** Nettoie une photo de page (ombres puis lignes courbées) et l'ajoute au PDF. */
    private fun addProcessed(pdf: PdfWriter, uri: Uri, straighten: Boolean, removeShadows: Boolean) {
        val src = context.contentResolver.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it) }
        // 1. ombres (avant le redressement : la détection des lignes est plus fiable sur fond uniforme)
        val clean = if (removeShadows) {
            try { Shadows.remove(src) } catch (e: Throwable) { src }
        } else src
        // 2. lignes courbées
        val page = if (straighten) {
            try { Dewarp.straighten(clean) } catch (e: Throwable) { clean }
        } else clean
        pdf.addPage(page)
        if (page !== clean) page.recycle()
        if (clean !== src) clean.recycle()
        src.recycle()
    }

    /** Rendu de chaque page d'un PDF quelconque (environ 200 dpi en A4). */
    private fun renderPages(file: File, each: (Bitmap) -> Unit) {
        ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY).use { fd ->
            PdfRenderer(fd).use { r ->
                for (i in 0 until r.pageCount) r.openPage(i).use { p ->
                    val w = 1654
                    val bmp = Bitmap.createBitmap(w, (w.toLong() * p.height / p.width).toInt().coerceAtLeast(1), Bitmap.Config.ARGB_8888)
                    bmp.eraseColor(Color.WHITE)
                    p.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT)
                    each(bmp)
                    bmp.recycle()
                }
            }
        }
    }

    fun rename(file: File, newName: String): File {
        val clean = newName.trim().replace(Regex("[\\\\/:*?\"<>|]"), "-").ifEmpty { file.nameWithoutExtension }
        if (clean == file.nameWithoutExtension) return file
        val target = unique(clean)
        file.renameTo(target)
        return target
    }

    private fun unique(base: String): File {
        var f = File(dir, "$base.pdf")
        var i = 2
        while (f.exists()) { f = File(dir, "$base ($i).pdf"); i++ }
        return f
    }

    /** Copie visible dans l'appli « Mes fichiers » : Téléchargements/Scanner. */
    fun saveToDownloads(file: File): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, file.name)
            put(MediaStore.Downloads.MIME_TYPE, "application/pdf")
            put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/Scanner")
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: return false
        return try {
            resolver.openOutputStream(uri)!!.use { out -> file.inputStream().use { it.copyTo(out) } }
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            true
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            false
        }
    }

    fun pageCount(file: File): Int = try {
        ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY).use { fd ->
            PdfRenderer(fd).use { it.pageCount }
        }
    } catch (e: Exception) { 0 }

    /** Vignette de la première page. */
    fun thumbnail(file: File, width: Int): Bitmap? = try {
        ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY).use { fd ->
            PdfRenderer(fd).use { renderer ->
                renderer.openPage(0).use { page ->
                    val height = (width.toFloat() * page.height / page.width).toInt().coerceAtLeast(1)
                    val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                    bmp.eraseColor(Color.WHITE)
                    page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
                    bmp
                }
            }
        }
    } catch (e: Exception) { null }
}
