package fr.vonteniente.scanner

import android.graphics.Bitmap
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream

/** PDF minimal : une image JPEG par page, page à la largeur A4. Fichiers légers. */
class PdfWriter(file: File) : AutoCloseable {
    private val out = CountingStream(file.outputStream().buffered())
    private val offsets = HashMap<Int, Long>()
    private val pages = ArrayList<Int>()
    private var nextId = 3   // 1 = catalogue, 2 = arbre des pages

    init { write("%PDF-1.4\n%âãÏÓ\n") }

    fun addPage(bmp: Bitmap, quality: Int = 85) {
        val jpg = ByteArrayOutputStream().also { bmp.compress(Bitmap.CompressFormat.JPEG, quality, it) }.toByteArray()
        addJpeg(jpg, bmp.width, bmp.height)
    }

    /** Ajoute une page à partir d'un JPEG déjà encodé (recopié tel quel, sans perte). */
    fun addJpeg(jpg: ByteArray, width: Int, height: Int) {
        val pw = 595.28
        val ph = pw * height / width
        val pageId = nextId++; val imgId = nextId++; val cntId = nextId++
        pages.add(pageId)
        obj(pageId) {
            write("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${f(pw)} ${f(ph)}] " +
                "/Resources << /XObject << /Im $imgId 0 R >> >> /Contents $cntId 0 R >>")
        }
        obj(imgId) {
            write("<< /Type /XObject /Subtype /Image /Width $width /Height $height " +
                "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpg.size} >>\nstream\n")
            out.write(jpg)
            write("\nendstream")
        }
        val cs = "q ${f(pw)} 0 0 ${f(ph)} 0 0 cm /Im Do Q"
        obj(cntId) { write("<< /Length ${cs.length} >>\nstream\n$cs\nendstream") }
    }

    override fun close() {
        obj(1) { write("<< /Type /Catalog /Pages 2 0 R >>") }
        obj(2) { write("<< /Type /Pages /Kids [${pages.joinToString(" ") { "$it 0 R" }}] /Count ${pages.size} >>") }
        val xref = out.count
        val total = nextId
        val sb = StringBuilder("xref\n0 $total\n0000000000 65535 f \n")
        for (i in 1 until total) sb.append(String.format(java.util.Locale.US, "%010d 00000 n \n", offsets[i] ?: 0L))
        sb.append("trailer\n<< /Size $total /Root 1 0 R >>\nstartxref\n$xref\n%%EOF")
        write(sb.toString())
        out.close()
    }

    companion object {
        private val IMAGE = Regex("/Subtype /Image /Width (\\d+) /Height (\\d+) [^>]*?/Filter /DCTDecode /Length (\\d+) >>\nstream\n")

        /**
         * Pages JPEG d'un PDF écrit par cette classe (dans l'ordre), ou null si le fichier
         * n'a pas cette forme (PDF venu d'ailleurs).
         */
        fun readJpegs(file: File): List<Triple<ByteArray, Int, Int>>? {
            val bytes = file.readBytes()
            val text = String(bytes, Charsets.ISO_8859_1)      // 1 octet = 1 caractère
            val out = ArrayList<Triple<ByteArray, Int, Int>>()
            for (m in IMAGE.findAll(text)) {
                val start = m.range.last + 1
                val len = m.groupValues[3].toInt()
                if (start + len > bytes.size) return null
                out.add(Triple(bytes.copyOfRange(start, start + len), m.groupValues[1].toInt(), m.groupValues[2].toInt()))
            }
            return out.ifEmpty { null }
        }
    }

    private fun obj(id: Int, body: () -> Unit) {
        offsets[id] = out.count
        write("$id 0 obj\n"); body(); write("\nendobj\n")
    }

    private fun write(s: String) = out.write(s.toByteArray(Charsets.ISO_8859_1))
    private fun f(v: Double) = String.format(java.util.Locale.US, "%.2f", v)

    private class CountingStream(private val inner: OutputStream) : OutputStream() {
        var count = 0L
        override fun write(b: Int) { inner.write(b); count++ }
        override fun write(b: ByteArray, off: Int, len: Int) { inner.write(b, off, len); count += len }
        override fun close() = inner.close()
        override fun flush() = inner.flush()
    }
}
