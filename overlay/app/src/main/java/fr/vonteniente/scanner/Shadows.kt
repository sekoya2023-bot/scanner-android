package fr.vonteniente.scanner

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Supprime les ombres (douces ou à bord net) et l'éclairage inégal ou coloré.
 *
 * On estime la couleur du papier en tout point puis on divise l'image par ce fond :
 * le papier devient blanc uniforme, l'encre et les images gardent leur contraste et leurs couleurs.
 *
 * Estimation du papier :
 * 1. fond provisoire par fermeture morphologique (efface les traits fins, garde net le bord d'une ombre) ;
 * 2. tout ce qui n'est pas du papier est masqué : encre (nettement plus sombre que le fond local)
 *    et zones colorées (photos, logos) ;
 * 3. les trous du masque sont comblés par convolution normalisée multi-échelle : on part d'un fond
 *    très lissé puis on affine là où le papier est visible. Une grande image ou un titre en gras
 *    n'assombrit donc plus le fond, et la limite d'une ombre nette reste nette (pas de halo).
 */
object Shadows {

    fun remove(src: Bitmap): Bitmap {
        val rgba = Mat(); Utils.bitmapToMat(src, rgba)
        val rgb = Mat(); Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB); rgba.release()
        val out = removeRgb(rgb); rgb.release()
        val outRgba = Mat(); Imgproc.cvtColor(out, outRgba, Imgproc.COLOR_RGB2RGBA); out.release()
        val bmp = Bitmap.createBitmap(outRgba.cols(), outRgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(outRgba, bmp); outRgba.release()
        return bmp
    }

    /**
     * Image RGB 8 bits -> image RGB 8 bits sans ombre, papier blanc.
     * Ne corrige que si c'est utile : une page déjà uniformément éclairée et blanche
     * (cas fréquent en sortie du scanner Google) est rendue telle quelle, pour ne pas
     * durcir ni épaissir le texte.
     */
    fun removeRgb(rgb: Mat): Mat {
        val p = paper(rgb)
        val (uneven, median) = lighting(p)
        if (uneven < 0.12) {
            if (median > 235) { p.release(); return rgb.clone() }       // déjà propre
            // éclairage uniforme mais papier grisé : simple remise au blanc globale
            val m = Core.mean(p); p.setTo(m)
        }
        Core.max(p, Scalar(8.0, 8.0, 8.0), p)
        val img32 = Mat(); rgb.convertTo(img32, CvType.CV_32FC3)
        val ratio = Mat(); Core.divide(img32, p, ratio)          // 1 = papier
        img32.release(); p.release()
        // rapport codé sur 8 bits (1 = 200), puis courbe : papier blanc franc, encre bien noire
        val out = Mat(); ratio.convertTo(out, CvType.CV_8UC3, 200.0); ratio.release()
        val lut = Mat(1, 256, CvType.CV_8U)
        lut.put(0, 0, ByteArray(256) { v ->
            // courbe douce : garde l'anticrénelage des lettres
            val x = ((v / 200.0 - 0.03) / (0.92 - 0.03)).coerceIn(0.0, 1.0)
            (255.0 * x.pow(1.15) + 0.5).toInt().toByte()
        })
        Core.LUT(out, lut, out); lut.release()
        return out
    }

    /** Couleur du papier en tout point (même taille que [rgb], 3 canaux, float). */
    fun paper(rgb: Mat): Mat {
        val w = rgb.cols(); val h = rgb.rows()
        val k = 1000.0 / max(w, h)
        val sw = max(1, (w * k).roundToInt()); val sh = max(1, (h * k).roundToInt())
        val small = Mat(); Imgproc.resize(rgb, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val gray = Mat(); Imgproc.cvtColor(small, gray, Imgproc.COLOR_RGB2GRAY)

        // 1. fond provisoire
        val b0 = Mat()
        Imgproc.morphologyEx(gray, b0, Imgproc.MORPH_CLOSE,
            Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(11.0, 11.0)))
        Imgproc.medianBlur(b0, b0, 5)

        // 2. masque de ce qui n'est pas du papier
        val g32 = Mat(); gray.convertTo(g32, CvType.CV_32F)
        val b32 = Mat(); b0.convertTo(b32, CvType.CV_32F, 0.86); b0.release()
        val ink = Mat(); Core.compare(g32, b32, ink, Core.CMP_LT)
        g32.release(); b32.release()
        val hsv = Mat(); Imgproc.cvtColor(small, hsv, Imgproc.COLOR_RGB2HSV)
        val sat = Mat(); Core.extractChannel(hsv, sat, 1); hsv.release()
        val colored = Mat(); Imgproc.threshold(sat, colored, 60.0, 255.0, Imgproc.THRESH_BINARY); sat.release()
        Core.bitwise_or(ink, colored, ink); colored.release()
        Imgproc.dilate(ink, ink, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0)))
        val wgt = Mat(); ink.convertTo(wgt, CvType.CV_32F, -1.0 / 255.0, 1.0); ink.release()   // 1 = papier

        // valeur de secours si aucune trace de papier : 9e décile de la luminosité
        val fallback = percentile(gray, 0.90); gray.release()

        // 3. comblement multi-échelle
        val small32 = Mat(); small.convertTo(small32, CvType.CV_32FC3); small.release()
        val w3 = Mat(); Core.merge(listOf(wgt, wgt, wgt), w3)
        val num3 = Mat(); Core.multiply(small32, w3, num3); small32.release(); w3.release()
        var p: Mat? = null
        for (sigma in doubleArrayOf(60.0, 20.0, 7.0, 2.5)) {
            val den = blurFast(wgt, sigma)
            val num = blurFast(num3, sigma)
            val denSafe = Mat(); Core.max(den, Scalar(1e-4), denSafe)
            val den3 = Mat(); Core.merge(listOf(denSafe, denSafe, denSafe), den3); denSafe.release()
            val ps = Mat(); Core.divide(num, den3, ps); num.release(); den3.release()
            if (p == null) {
                val none = Mat(); Core.compare(den, Scalar(1e-3), none, Core.CMP_LE)
                ps.setTo(Scalar(fallback, fallback, fallback), none); none.release()
                p = ps
            } else {
                // a = confiance dans l'échelle fine (beaucoup de papier visible autour)
                val a = Mat(); Core.multiply(den, Scalar(1.0 / 0.35), a)
                Core.min(a, Scalar(1.0), a)
                val a3 = Mat(); Core.merge(listOf(a, a, a), a3); a.release()
                Core.subtract(ps, p, ps)              // ps = ps - p
                Core.multiply(ps, a3, ps)             // ps = a (ps - p)
                Core.add(p, ps, p)                    // p = p + a (ps - p)
                ps.release(); a3.release()
            }
            den.release()
        }
        wgt.release(); num3.release()
        val pSmall = p!!
        Imgproc.GaussianBlur(pSmall, pSmall, Size(0.0, 0.0), 1.2)
        val full = Mat(); Imgproc.resize(pSmall, full, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        pSmall.release()
        return full
    }

    /**
     * Uniformité de l'éclairage : (écart entre papier le plus clair et le plus sombre) / plus clair,
     * et luminosité médiane du papier.
     */
    private fun lighting(p: Mat): Pair<Double, Double> {
        val small = Mat()
        Imgproc.resize(p, small, Size(160.0, 160.0 * p.rows() / p.cols()), 0.0, 0.0, Imgproc.INTER_AREA)
        val s8 = Mat(); small.convertTo(s8, CvType.CV_8UC3); small.release()
        val g = Mat(); Imgproc.cvtColor(s8, g, Imgproc.COLOR_RGB2GRAY); s8.release()
        val lo = percentile(g, 0.02); val mid = percentile(g, 0.50); val hi = percentile(g, 0.98)
        g.release()
        return Pair((hi - lo) / max(hi, 1.0), mid)
    }

    /** Flou gaussien large calculé à résolution réduite (même résultat, bien plus rapide). */
    private fun blurFast(m: Mat, sigma: Double): Mat {
        val out = Mat()
        val f = sigma / 3.0
        if (f <= 1.5) { Imgproc.GaussianBlur(m, out, Size(0.0, 0.0), sigma); return out }
        val w = m.cols(); val h = m.rows()
        val sw = max(1, (w / f).roundToInt()); val sh = max(1, (h / f).roundToInt())
        val s = Mat(); Imgproc.resize(m, s, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        Imgproc.GaussianBlur(s, s, Size(0.0, 0.0), sigma * sw / w)
        Imgproc.resize(s, out, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        s.release()
        return out
    }

    private fun percentile(gray8: Mat, q: Double): Double {
        val n = gray8.rows() * gray8.cols()
        val px = ByteArray(n); gray8.get(0, 0, px)
        val hist = IntArray(256)
        for (b in px) hist[b.toInt() and 0xff]++
        var acc = 0; val target = (n * q).toInt()
        for (v in 0 until 256) { acc += hist[v]; if (acc >= target) return v.toDouble() }
        return 255.0
    }
}
