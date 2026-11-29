package fr.vonteniente.scanner

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Redresse les lignes de texte courbées (feuille pliée ou gondolée).
 * 1. repère chaque ligne de texte ;
 * 2. mesure sa courbure (polynôme de degré 3) ;
 * 3. en déduit un champ de déplacement vertical pour toute la page ;
 * 4. rééchantillonne l'image pour rendre les lignes droites.
 * Deux passes : la seconde corrige le petit résidu de la première.
 */
object Dewarp {

    private class Curve(val x0: Int, val x1: Int, val p: DoubleArray, val xm: Double, val xs: Double) {
        fun y(x: Double): Double {
            val t = (x - xm) / xs
            return p[0] + t * (p[1] + t * (p[2] + t * p[3]))
        }
    }

    fun straighten(src: Bitmap): Bitmap {
        val rgba = Mat()
        Utils.bitmapToMat(src, rgba)
        var img = rgba
        repeat(2) {
            val next = once(img) ?: return@repeat
            if (img !== rgba) img.release()
            img = next
        }
        if (img === rgba) return src
        val out = Bitmap.createBitmap(img.cols(), img.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(img, out)
        img.release(); rgba.release()
        return out
    }

    private fun once(img: Mat): Mat? {
        val w = img.cols(); val h = img.rows()
        val gray = Mat(); Imgproc.cvtColor(img, gray, Imgproc.COLOR_RGBA2GRAY)
        val curves = lineCurves(gray, w, h)
        gray.release()
        if (curves.size < 3) return null

        // champ de déplacement sur une grille grossière
        val gw = 64; val gh = 96
        val gx = DoubleArray(gw) { it * (w - 1.0) / (gw - 1) }
        val rows = curves.map { c ->
            val y0 = c.y((c.x0 + c.x1) / 2.0)
            y0 to DoubleArray(gw) { j -> c.y(gx[j].coerceIn(c.x0.toDouble(), c.x1.toDouble())) - y0 }
        }.sortedBy { it.first }
        val sorted = curves.sortedBy { it.y((it.x0 + it.x1) / 2.0) }
        val margin = w * 0.08
        val grid = FloatArray(gh * gw)
        for (j in 0 until gw) {
            var idx = rows.indices.filter { sorted[it].x0 - margin <= gx[j] && gx[j] <= sorted[it].x1 + margin }
            if (idx.size < 2) idx = rows.indices.toList()
            val ys = DoubleArray(idx.size) { rows[idx[it]].first }
            for (i in 0 until gh) {
                val y = i * (h - 1.0) / (gh - 1)
                grid[i * gw + j] = interp(y, ys) { rows[idx[it]].second[j] }.coerceIn(-h * 0.03, h * 0.03).toFloat()
            }
        }
        val field = Mat(gh, gw, CvType.CV_32F); field.put(0, 0, grid)
        Imgproc.GaussianBlur(field, field, Size(0.0, 0.0), 1.2)
        val full = Mat(); Imgproc.resize(field, full, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_CUBIC)
        field.release()

        val rowIdx = Mat(1, w, CvType.CV_32F); rowIdx.put(0, 0, FloatArray(w) { it.toFloat() })
        val colIdx = Mat(h, 1, CvType.CV_32F); colIdx.put(0, 0, FloatArray(h) { it.toFloat() })
        val mapX = Mat(); Core.repeat(rowIdx, h, 1, mapX)
        val mapY = Mat(); Core.repeat(colIdx, 1, w, mapY)
        Core.add(mapY, full, mapY)
        rowIdx.release(); colIdx.release(); full.release()

        val out = Mat()
        Imgproc.remap(img, out, mapX, mapY, Imgproc.INTER_CUBIC, Core.BORDER_CONSTANT, Scalar(255.0, 255.0, 255.0, 255.0))
        mapX.release(); mapY.release()
        return out
    }

    /** Interpolation linéaire de f(index) aux positions ys (triées), prolongée à plat aux extrémités. */
    private inline fun interp(y: Double, ys: DoubleArray, f: (Int) -> Double): Double {
        if (y <= ys[0]) return f(0)
        if (y >= ys[ys.size - 1]) return f(ys.size - 1)
        var k = 1
        while (ys[k] < y) k++
        val a = ys[k - 1]; val b = ys[k]
        val t = if (b > a) (y - a) / (b - a) else 0.0
        return f(k - 1) * (1 - t) + f(k) * t
    }

    private fun lineCurves(gray: Mat, w: Int, h: Int): List<Curve> {
        val bw = Mat()
        Imgproc.adaptiveThreshold(gray, bw, 255.0, Imgproc.ADAPTIVE_THRESH_MEAN_C, Imgproc.THRESH_BINARY_INV, 51, 15.0)
        val k = max(15, w / 60)
        val blobs = Mat()
        Imgproc.morphologyEx(bw, blobs, Imgproc.MORPH_CLOSE, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(k.toDouble(), 3.0)))
        Imgproc.morphologyEx(blobs, blobs, Imgproc.MORPH_OPEN, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size((k / 2).toDouble(), 1.0)))
        val lab = Mat(); val stats = Mat(); val cent = Mat()
        val n = Imgproc.connectedComponentsWithStats(blobs, lab, stats, cent, 8, CvType.CV_32S)
        blobs.release(); cent.release()

        val labels = IntArray(w * h); lab.get(0, 0, labels); lab.release()
        val ink = ByteArray(w * h); bw.get(0, 0, ink); bw.release()
        val st = IntArray(5)
        val curves = ArrayList<Curve>()
        for (i in 1 until n) {
            stats.get(i, 0, st)
            val x = st[0]; val y = st[1]; val cw = st[2]; val ch = st[3]
            if (cw < w * 0.05 || ch > h * 0.04 || ch < 6 || cw.toDouble() / ch < 3) continue
            val px = ArrayList<Double>(); val py = ArrayList<Double>()
            var c = 0
            while (c < cw) {
                var lo = -1; var hi = -1
                for (r in 0 until ch) {
                    val idx = (y + r) * w + x + c
                    if (labels[idx] == i && ink[idx].toInt() != 0) { if (lo < 0) lo = r; hi = r }
                }
                if (lo >= 0) { px.add((x + c).toDouble()); py.add(y + (lo + hi) / 2.0) }
                c += 4
            }
            if (px.size < 12) continue
            val deg = if (cw >= w * 0.25) 3 else 1   // ligne courte : seulement l'inclinaison
            val xm = x + cw / 2.0; val xs = max(1.0, cw / 2.0)
            var p = polyfit3(px, py, xm, xs, null, deg) ?: continue
            // écarte les points aberrants (lettres hautes ou basses) puis réajuste
            val res = DoubleArray(px.size) { py[it] - Curve(0, 0, p, xm, xs).y(px[it]) }
            val mean = res.average()
            val sd = sqrt(res.sumOf { (it - mean) * (it - mean) } / res.size) + 1e-6
            val keep = BooleanArray(px.size) { abs(res[it]) < 2.5 * sd }
            p = polyfit3(px, py, xm, xs, keep, deg) ?: p
            curves.add(Curve(x, x + cw, p, xm, xs))
        }
        stats.release()
        return curves
    }

    /** Moindres carrés degré 3 sur t = (x - xm) / xs (bien conditionné). */
    private fun polyfit3(px: List<Double>, py: List<Double>, xm: Double, xs: Double, keep: BooleanArray?, deg: Int): DoubleArray? {
        val n = deg + 1
        val a = Array(n) { DoubleArray(n + 1) }
        var count = 0
        for (k in px.indices) {
            if (keep != null && !keep[k]) continue
            count++
            val t = (px[k] - xm) / xs
            val pw = doubleArrayOf(1.0, t, t * t, t * t * t)
            for (r in 0 until n) {
                for (c in 0 until n) a[r][c] += pw[r] * pw[c]
                a[r][n] += pw[r] * py[k]
            }
        }
        if (count < 6) return null
        for (col in 0 until n) {
            var piv = col
            for (r in col + 1 until n) if (abs(a[r][col]) > abs(a[piv][col])) piv = r
            if (abs(a[piv][col]) < 1e-12) return null
            val tmp = a[col]; a[col] = a[piv]; a[piv] = tmp
            for (r in 0 until n) if (r != col) {
                val f = a[r][col] / a[col][col]
                for (c in col..n) a[r][c] -= f * a[col][c]
            }
        }
        // coefficients manquants (degré 1) = 0
        return DoubleArray(4) { if (it < n) a[it][n] / a[it][it] else 0.0 }
    }

    @Suppress("unused")
    private fun clamp(v: Int, lo: Int, hi: Int) = min(hi, max(lo, v))
}
