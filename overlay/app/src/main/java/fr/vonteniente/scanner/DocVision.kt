package fr.vonteniente.scanner

import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.features2d.DescriptorMatcher
import org.opencv.features2d.ORB
import org.opencv.imgproc.Imgproc
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** Vision : détection de la feuille, qualité des zones, assemblage des photos. */
object DocVision {

    const val COLS = 4
    const val ROWS = 6
    const val GOOD = 0.82f

    // ---------- détection de la feuille ----------

    /** Coins de la feuille (haut-gauche, haut-droit, bas-droit, bas-gauche) dans [gray], ou null. */
    fun detect(gray: Mat): Array<Point>? {
        val w = gray.cols(); val h = gray.rows()
        val blur = Mat(); Imgproc.GaussianBlur(gray, blur, Size(5.0, 5.0), 0.0)
        // 1. contours nets (feuille sur fond contrasté)
        val edges = Mat(); Imgproc.Canny(blur, edges, 40.0, 120.0)
        Imgproc.dilate(edges, edges, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0)))
        var quad = biggestQuad(edges, w, h)
        edges.release()
        // 2. sinon : zone claire (feuille blanche sur fond plus sombre)
        if (quad == null) {
            val bin = Mat()
            Imgproc.threshold(blur, bin, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
            Imgproc.morphologyEx(bin, bin, Imgproc.MORPH_CLOSE,
                Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(9.0, 9.0)))
            quad = biggestQuad(bin, w, h)
            bin.release()
        }
        blur.release()
        return quad
    }

    private fun biggestQuad(bin: Mat, w: Int, h: Int): Array<Point>? {
        val contours = ArrayList<MatOfPoint>()
        val hier = Mat()
        Imgproc.findContours(bin, contours, hier, Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE)
        hier.release()
        val minArea = w * h * 0.18
        var best: Array<Point>? = null
        var bestArea = 0.0
        for (c in contours) {
            val area = Imgproc.contourArea(c)
            if (area < minArea || area <= bestArea) continue
            val c2 = MatOfPoint2f(*c.toArray())
            val peri = Imgproc.arcLength(c2, true)
            val approx = MatOfPoint2f()
            Imgproc.approxPolyDP(c2, approx, 0.02 * peri, true)
            val pts = approx.toArray()
            if (pts.size == 4 && Imgproc.isContourConvex(MatOfPoint(*pts))) {
                best = order(pts); bestArea = area
            }
        }
        return best
    }

    fun order(p: Array<Point>): Array<Point> {
        val tl = p.minByOrNull { it.x + it.y }!!
        val br = p.maxByOrNull { it.x + it.y }!!
        val tr = p.maxByOrNull { it.x - it.y }!!
        val bl = p.minByOrNull { it.x - it.y }!!
        return arrayOf(tl, tr, br, bl)
    }

    /** Déplacement moyen des coins, en fraction de la largeur. */
    fun moved(a: Array<Point>, b: Array<Point>, width: Int): Double =
        (0 until 4).sumOf { hypot(a[it].x - b[it].x, a[it].y - b[it].y) } / 4.0 / width

    fun sharpness(gray: Mat): Double {
        val lap = Mat(); Imgproc.Laplacian(gray, lap, CvType.CV_64F)
        val mean = MatOfDouble(); val sd = MatOfDouble()
        Core.meanStdDev(lap, mean, sd); lap.release()
        val s = sd.toArray()[0]; return s * s
    }

    // ---------- redressement ----------

    /** Feuille redressée en rectangle (taille d'après les côtés, côté long ≤ maxSide). */
    fun warp(rgb: Mat, q: Array<Point>, maxSide: Int = 2400, size: Size? = null): Mat {
        var w = max(hypot(q[1].x - q[0].x, q[1].y - q[0].y), hypot(q[2].x - q[3].x, q[2].y - q[3].y))
        var h = max(hypot(q[3].x - q[0].x, q[3].y - q[0].y), hypot(q[2].x - q[1].x, q[2].y - q[1].y))
        val k = min(1.0, maxSide / max(w, h)); w *= k; h *= k
        val out = size ?: Size(w.roundToInt().toDouble(), h.roundToInt().toDouble())
        val src = MatOfPoint2f(*q)
        val dst = MatOfPoint2f(Point(0.0, 0.0), Point(out.width, 0.0), Point(out.width, out.height), Point(0.0, out.height))
        val m = Imgproc.getPerspectiveTransform(src, dst)
        val res = Mat()
        Imgproc.warpPerspective(rgb, res, m, out, Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
        m.release()
        return res
    }

    // ---------- qualité des zones ----------

    /**
     * Note de 0 à 1 par zone (ROWS × COLS) d'une page redressée :
     * 1 = papier bien éclairé, sans reflet ; bas = ombre ; 0 = reflet (blanc brûlé).
     */
    fun zones(page: Mat): FloatArray {
        val small = Mat(); Imgproc.resize(page, small, Size(240.0, 336.0), 0.0, 0.0, Imgproc.INTER_AREA)
        val gray = Mat(); Imgproc.cvtColor(small, gray, Imgproc.COLOR_RGB2GRAY); small.release()
        val bg = Mat()
        Imgproc.morphologyEx(gray, bg, Imgproc.MORPH_CLOSE,
            Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(15.0, 15.0)))
        val cells = Mat(); Imgproc.resize(bg, cells, Size(COLS.toDouble(), ROWS.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val hot = Mat(); Imgproc.threshold(gray, hot, 250.0, 255.0, Imgproc.THRESH_BINARY)
        val glareCells = Mat(); Imgproc.resize(hot, glareCells, Size(COLS.toDouble(), ROWS.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val b = ByteArray(ROWS * COLS); cells.get(0, 0, b)
        val g = ByteArray(ROWS * COLS); glareCells.get(0, 0, g)
        listOf(gray, bg, cells, hot, glareCells).forEach { it.release() }
        val v = IntArray(b.size) { b[it].toInt() and 0xff }
        val median = v.sorted()[v.size / 2]
        // reflet = zone brûlée nettement plus claire que le reste de la page
        // (une page entièrement très claire n'est pas un reflet)
        val glare = BooleanArray(v.size) { i -> (g[i].toInt() and 0xff) / 255f > 0.25f && v[i] - median > 25 }
        val top = max(1, v.indices.filter { !glare[it] }.maxOfOrNull { v[it] } ?: 1).toFloat()
        return FloatArray(v.size) { i -> if (glare[i]) 0f else (v[i] / top).coerceIn(0f, 1f) }
    }

    // ---------- assemblage ----------

    /** Recale [img] sur [ref] (même taille) par points remarquables ; renvoie [img] tel quel si échec. */
    fun align(ref: Mat, img: Mat): Mat {
        val g1 = Mat(); Imgproc.cvtColor(ref, g1, Imgproc.COLOR_RGB2GRAY)
        val g2 = Mat(); Imgproc.cvtColor(img, g2, Imgproc.COLOR_RGB2GRAY)
        try {
            val orb = ORB.create(4000)
            val k1 = MatOfKeyPoint(); val d1 = Mat(); orb.detectAndCompute(g1, Mat(), k1, d1)
            val k2 = MatOfKeyPoint(); val d2 = Mat(); orb.detectAndCompute(g2, Mat(), k2, d2)
            if (d1.empty() || d2.empty()) return img
            val matches = MatOfDMatch()
            DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING).match(d2, d1, matches)
            val ms = matches.toArray().sortedBy { it.distance }.take(1500)
            if (ms.size < 30) return img
            val kp1 = k1.toArray(); val kp2 = k2.toArray()
            val src = MatOfPoint2f(*ms.map { kp2[it.queryIdx].pt }.toTypedArray())
            val dst = MatOfPoint2f(*ms.map { kp1[it.trainIdx].pt }.toTypedArray())
            val hm = Calib3d.findHomography(src, dst, Calib3d.RANSAC, 3.0)
            if (hm.empty()) return img
            val out = Mat()
            Imgproc.warpPerspective(img, out, hm, ref.size(), Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
            return out
        } catch (e: Throwable) {
            return img
        } finally { g1.release(); g2.release() }
    }

    /**
     * Assemble les pages (déjà redressées, même taille) : chaque zone vient surtout
     * de la photo où elle est la mieux éclairée ; raccords adoucis. Ombres retirées.
     */
    fun fuse(pages: List<Mat>, notes: List<FloatArray>): Mat {
        val ref = pages[0]
        val size = ref.size()
        val cleaned = pages.mapIndexed { i, p ->
            val aligned = if (i == 0) p else align(ref, p)
            Shadows.removeRgb(aligned)
        }
        if (pages.size == 1) return cleaned[0]
        val acc = Mat.zeros(size, CvType.CV_32FC3)
        val wsum = Mat.zeros(size, CvType.CV_32F)
        for (i in cleaned.indices) {
            val grid = Mat(ROWS, COLS, CvType.CV_32F)
            grid.put(0, 0, FloatArray(ROWS * COLS) { Math.pow(notes[i][it].toDouble().coerceAtLeast(0.05), 8.0).toFloat() })
            val wmap = Mat(); Imgproc.resize(grid, wmap, size, 0.0, 0.0, Imgproc.INTER_LINEAR); grid.release()
            Core.add(wmap, Scalar(1e-6), wmap)
            val img32 = Mat(); cleaned[i].convertTo(img32, CvType.CV_32FC3)
            val w3 = Mat(); Core.merge(listOf(wmap, wmap, wmap), w3)
            Core.multiply(img32, w3, img32)
            Core.add(acc, img32, acc); Core.add(wsum, wmap, wsum)
            img32.release(); w3.release(); wmap.release()
        }
        val ws3 = Mat(); Core.merge(listOf(wsum, wsum, wsum), ws3)
        Core.divide(acc, ws3, acc)
        val out = Mat(); acc.convertTo(out, CvType.CV_8UC3)
        acc.release(); ws3.release(); wsum.release()
        cleaned.forEach { it.release() }
        return out
    }
}
