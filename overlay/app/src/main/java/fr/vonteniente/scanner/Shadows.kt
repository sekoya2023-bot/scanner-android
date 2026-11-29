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
import kotlin.math.min

/**
 * Supprime les ombres et l'éclairage inégal.
 * On estime la couleur du papier en tout point (on efface le texte par une
 * « fermeture » morphologique puis on lisse), et on divise l'image par ce fond :
 * le papier devient uniformément blanc, le texte garde son contraste.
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

    /** Fond du papier (même taille que l'image, 3 canaux, 8 bits). */
    fun paper(rgb: Mat): Mat {
        val w = rgb.cols(); val h = rgb.rows()
        val k = max(15, min(w, h) / 40) or 1
        val small = Mat()
        Imgproc.resize(rgb, small, Size(max(1, w / 4).toDouble(), max(1, h / 4).toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val ks = (k / 4) * 2 + 1
        Imgproc.morphologyEx(small, small, Imgproc.MORPH_CLOSE,
            Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(ks.toDouble(), ks.toDouble())))
        Imgproc.medianBlur(small, small, max(3, (k / 4) or 1))
        Imgproc.GaussianBlur(small, small, Size(0.0, 0.0), k / 8.0)
        val bg = Mat()
        Imgproc.resize(small, bg, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_CUBIC)
        small.release()
        return bg
    }

    /** Image RGB 8 bits -> image RGB 8 bits sans ombre, fond blanc. */
    fun removeRgb(rgb: Mat): Mat {
        val bg = paper(rgb)
        val img32 = Mat(); rgb.convertTo(img32, CvType.CV_32F)
        val bg32 = Mat(); bg.convertTo(bg32, CvType.CV_32F); bg.release()
        Core.max(bg32, Scalar(1.0, 1.0, 1.0), bg32)
        val out32 = Mat(); Core.divide(img32, bg32, out32, 245.0)   // papier -> blanc
        img32.release(); bg32.release()
        val out = Mat(); out32.convertTo(out, CvType.CV_8U); out32.release()
        // papier franchement blanc (efface le verso qui transparaît) et encre foncée :
        // courbe qui fonce les gris du texte au lieu de les pâlir
        val lut = Mat(1, 256, CvType.CV_8U)
        lut.put(0, 0, ByteArray(256) { v ->
            val x = ((v - 10.0) / (235.0 - 10.0)).coerceIn(0.0, 1.0)
            (255.0 * Math.pow(x, 1.8)).toInt().toByte()
        })
        Core.LUT(out, lut, out); lut.release()
        return out
    }
}
