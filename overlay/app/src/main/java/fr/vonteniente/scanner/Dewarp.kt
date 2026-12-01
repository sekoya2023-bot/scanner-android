package fr.vonteniente.scanner

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Redresse une page courbée (livre ouvert, feuille gondolée ou roulée) : lignes droites
 * ET lettres remises à leur vraie largeur.
 *
 * Principe (modèle 3D de la feuille, dans l'esprit de « page-dewarp ») :
 * 1. on repère les lignes de texte et on échantillonne des points le long de chacune ;
 * 2. on suppose que la feuille est une surface z = f(x, y) qui se courbe surtout dans le sens
 *    des lignes (polynôme en x dont les coefficients varient le long de la page : la feuille peut
 *    être plus roulée en bas qu'en haut), vue par une caméra en perspective ;
 * 3. on ajuste la pose de la feuille, sa forme, la hauteur de chaque ligne et la position de
 *    chaque point (moindres carrés de Levenberg-Marquardt) pour que les lignes, droites sur la
 *    feuille à plat, retombent exactement sur ce qu'on voit dans la photo ;
 * 4. on « déroule » la feuille : chaque rangée de la page est parcourue à abscisse curviligne
 *    constante, ce qui rend leur largeur aux lettres tassées près de la reliure.
 *
 * Garde-fous : page déjà plate -> inchangée ; ajustement peu fiable -> correction ligne par ligne
 * ([DewarpLines]) ; pas assez de texte -> inchangée.
 */
object Dewarp {

    private const val FOCAL = 1.2
    private const val NC = 4                 // coefficients du polynôme de forme
    private const val NG = 6 + 2 * NC        // pose (6) + forme (NC) + variation de forme le long de la page (NC)
    private const val WORK = 1400.0          // côté long de l'image de travail

    fun straighten(src: Bitmap): Bitmap {
        val rgba = Mat(); Utils.bitmapToMat(src, rgba)
        val out = straightenMat(rgba)
        rgba.release()
        if (out == null) return src
        val bmp = Bitmap.createBitmap(out.cols(), out.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(out, bmp)
        out.release()
        return bmp
    }

    /** Image RGBA ou RGB -> nouvelle image redressée, ou null si rien à faire. */
    fun straightenMat(img: Mat): Mat? = when (val r = model(img)) {
        is Result.Done -> r.mat
        Result.Flat, Result.NoText -> null
        Result.Unreliable -> DewarpLines.apply(img)
    }

    private sealed interface Result {
        class Done(val mat: Mat) : Result
        object Flat : Result
        object NoText : Result
        object Unreliable : Result
    }

    // ------------------------------------------------------------------ modèle de feuille

    /**
     * Feuille : point (x, y) de la page à plat -> (x, y, z) avec
     * z = pw · u(1-u) · Σ c_k(y) u^k,  u = x / pw,  c_k(y) = g[6+k] + g[6+NC+k] · (y/ph - 0.5),
     * puis rotation g[0..2] (Rodrigues), translation g[3..5], projection de focale FOCAL.
     * Coordonnées image « normalisées » : (pixel - centre) / (côté long / 2).
     */
    private class Model(val g: DoubleArray, val pw: Double, val ph: Double) {
        private val r = rodrigues(g[0], g[1], g[2])
        private val c = DoubleArray(NC)

        private fun coefs(y: Double) {
            val t = y / ph - 0.5
            for (k in 0 until NC) c[k] = g[6 + k] + g[6 + NC + k] * t
        }

        fun z(x: Double, y: Double): Double {
            coefs(y)
            val u = x / pw
            var poly = 0.0
            for (k in NC - 1 downTo 0) poly = poly * u + c[k]
            return pw * u * (1 - u) * poly
        }

        /** Pente dz/dx. */
        fun dz(x: Double, y: Double): Double {
            coefs(y)
            val u = x / pw
            var poly = 0.0; var dpoly = 0.0
            for (k in NC - 1 downTo 0) { dpoly = dpoly * u + poly; poly = poly * u + c[k] }
            return (1 - 2 * u) * poly + u * (1 - u) * dpoly
        }

        /** Projection de (x, y) ; écrit (u, v) dans out[off], out[off+1]. */
        fun proj(x: Double, y: Double, out: DoubleArray, off: Int = 0) {
            val zz = z(x, y)
            val px = r[0] * x + r[1] * y + r[2] * zz + g[3]
            val py = r[3] * x + r[4] * y + r[5] * zz + g[4]
            val pz = r[6] * x + r[7] * y + r[8] * zz + g[5]
            out[off] = FOCAL * px / pz
            out[off + 1] = FOCAL * py / pz
        }
    }

    private fun rodrigues(rx: Double, ry: Double, rz: Double): DoubleArray {
        val th = sqrt(rx * rx + ry * ry + rz * rz)
        if (th < 1e-12) return doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        val kx = rx / th; val ky = ry / th; val kz = rz / th
        val c = cos(th); val s = sin(th); val v = 1 - c
        return doubleArrayOf(
            c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s,
            ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s,
            kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v)
    }

    // ------------------------------------------------------------------ pipeline

    private fun model(img: Mat): Result {
        val bigW = img.cols(); val bigH = img.rows()
        val k = WORK / max(bigW, bigH)
        val small = Mat()
        Imgproc.resize(img, small, Size((bigW * k).roundToInt().toDouble(), (bigH * k).roundToInt().toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val gray = Mat()
        Imgproc.cvtColor(small, gray, if (img.channels() == 4) Imgproc.COLOR_RGBA2GRAY else Imgproc.COLOR_RGB2GRAY)
        small.release()
        val w = gray.cols(); val h = gray.rows()
        val spans = textSpans(gray)
        gray.release()
        if (spans.size < 4) return Result.NoText
        // lignes déjà droites (cas courant : le scanner Google a déjà aplati la page) -> on ne touche à rien
        if (!curved(spans)) return Result.Flat

        val sc = max(w, h) / 2.0
        val pw = w / sc; val ph = h / sc
        val norm = spans.map { s -> Array(s.size) { i -> doubleArrayOf((s[i][0] - w / 2.0) / sc, (s[i][1] - h / 2.0) / sc) } }

        // départ : page plate face à la caméra, coin haut-gauche de l'image à l'origine
        val g0 = DoubleArray(NG).also { it[3] = -w / 2.0 / sc; it[4] = -h / 2.0 / sc; it[5] = FOCAL }
        var fit = adjust(norm, pw, ph, g0) ?: return Result.Unreliable

        // seconde passe sans les points aberrants
        val kept = ArrayList<Array<DoubleArray>>()
        run {
            val m = Model(fit.g, pw, ph)
            val res = ArrayList<Double>()
            val tmp = DoubleArray(2)
            var idx = 0
            val perPoint = DoubleArray(fit.x.size)
            for ((s, span) in norm.withIndex()) for (p in span) {
                m.proj(fit.x[idx], fit.y[s], tmp)
                perPoint[idx] = sqrt((tmp[0] - p[0]) * (tmp[0] - p[0]) + (tmp[1] - p[1]) * (tmp[1] - p[1]))
                res.add(perPoint[idx]); idx++
            }
            val med = res.sorted()[res.size / 2]
            val lim = max(3 * med, 1.0 / sc)
            idx = 0
            for (span in norm) {
                val keep = span.filterIndexed { i, _ -> perPoint[idx + i] < lim }
                idx += span.size
                if (keep.size >= 5) kept.add(keep.toTypedArray())
            }
        }
        if (kept.size < 4) return Result.Unreliable
        fit = adjust(kept, pw, ph, fit.g) ?: return Result.Unreliable
        if (fit.rms * sc > h * 0.004) return Result.Unreliable
        val m = Model(fit.g, pw, ph)

        // étendue de la page : rétroprojection des bords de l'image
        val g = fit.g
        fun back(pxl: Double, pyl: Double): DoubleArray {
            val px = (pxl - w / 2.0) / sc; val py = (pyl - h / 2.0) / sc
            return backproject(m, px, py, px * g[5] / FOCAL - g[3], py * g[5] / FOCAL - g[4])
        }
        val ts = DoubleArray(9) { 0.1 + 0.1 * it }
        val xmin = median(ts.map { back(0.0, it * h)[0] })
        val xmax = median(ts.map { back(w.toDouble(), it * h)[0] })
        val ymin = median(ts.map { back(it * w, 0.0)[1] })
        val ymax = median(ts.map { back(it * w, h.toDouble())[1] })
        if (!(xmax > xmin && ymax > ymin) || xmin.isNaN() || ymin.isNaN()) return Result.Unreliable

        // grille de sortie ; abscisse curviligne par rangée (déroulé de la feuille)
        val step = 8
        val hOut = bigH
        val gh = ceil(hOut / step.toDouble()).toInt()
        val yq = DoubleArray(gh) { j -> ymin + ((j + 0.5) * hOut / gh - 0.5) / (hOut - 1) * (ymax - ymin) }
        val nt = 512
        val xt = DoubleArray(nt) { xmin + (xmax - xmin) * it / (nt - 1) }
        val arc = Array(gh) { j ->
            val s = DoubleArray(nt)
            var prev = sqrt(1 + m.dz(xt[0], yq[j]).let { it * it })
            for (i in 1 until nt) {
                val cur = sqrt(1 + m.dz(xt[i], yq[j]).let { it * it })
                s[i] = s[i - 1] + (prev + cur) / 2 * (xt[i] - xt[i - 1])
                prev = cur
            }
            s
        }
        val ratio = median(arc.map { it[nt - 1] }) / (xmax - xmin)
        if (ratio !in 0.97..1.3) return Result.Unreliable
        val wOut = (bigW * ratio).roundToInt()
        val gw = ceil(wOut / step.toDouble()).toInt()

        val big = max(bigW, bigH) / 2.0
        val mapX = FloatArray(gh * gw); val mapY = FloatArray(gh * gw)
        val tmp = DoubleArray(2)
        var disp = 0.0
        for (j in 0 until gh) {
            val s = arc[j]; val total = s[nt - 1]
            val iy = (j + 0.5) * bigH / gh - 0.5
            for (i in 0 until gw) {
                val u = (i + 0.5) * wOut / gw - 0.5
                val x = interp(u / (wOut - 1) * total, s, xt)
                m.proj(x, yq[j], tmp)
                val mx = tmp[0] * big + bigW / 2.0; val my = tmp[1] * big + bigH / 2.0
                mapX[j * gw + i] = mx.toFloat(); mapY[j * gw + i] = my.toFloat()
                val ix = (i + 0.5) * bigW / gw - 0.5
                disp = max(disp, max(abs(mx - ix), abs(my - iy)))
            }
        }
        // page déjà plate : on ne touche à rien (évite un rééchantillonnage inutile)
        if (disp < 0.004 * max(bigW, bigH)) return Result.Flat

        val smallX = Mat(gh, gw, CvType.CV_32F); smallX.put(0, 0, mapX)
        val smallY = Mat(gh, gw, CvType.CV_32F); smallY.put(0, 0, mapY)
        val fullX = Mat(); Imgproc.resize(smallX, fullX, Size(wOut.toDouble(), hOut.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val fullY = Mat(); Imgproc.resize(smallY, fullY, Size(wOut.toDouble(), hOut.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        smallX.release(); smallY.release()
        val out = Mat()
        Imgproc.remap(img, out, fullX, fullY, Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
        fullX.release(); fullY.release()
        return Result.Done(out)
    }

    /**
     * Vrai si la page est réellement courbée : au moins 20 % des lignes ont une flèche
     * (écart d'une parabole à sa corde) de plus de 4 px dans l'image de travail.
     * Pages plates mesurées : flèche typique < 2 px ; page gondolée : 5 à 15 px.
     */
    private fun curved(spans: List<Array<DoubleArray>>): Boolean {
        var n = 0; var bent = 0
        for (s in spans) {
            if (s.size < 8) continue
            val lo = s.minOf { it[0] }; val hi = s.maxOf { it[0] }
            val xm = (lo + hi) / 2; val hw = max(1.0, (hi - lo) / 2)
            val m = Array(3) { DoubleArray(3) }; val b = DoubleArray(3)
            for (p in s) {
                val t = (p[0] - xm) / hw
                val pw = doubleArrayOf(t * t, t, 1.0)
                for (r in 0..2) { for (c in 0..2) m[r][c] += pw[r] * pw[c]; b[r] += pw[r] * p[1] }
            }
            val coef = solve(m, b) ?: continue
            n++
            if (abs(coef[0]) > 4.0) bent++
        }
        return n > 0 && bent >= 0.2 * n
    }

    private fun median(v: List<Double>): Double {
        val s = v.filter { !it.isNaN() }.sorted()
        return if (s.isEmpty()) Double.NaN else s[s.size / 2]
    }

    /** x tel que s(x) = target, s croissant tabulé sur xs. */
    private fun interp(target: Double, s: DoubleArray, xs: DoubleArray): Double {
        if (target <= s[0]) return xs[0]
        if (target >= s[s.size - 1]) return xs[xs.size - 1]
        var lo = 0; var hi = s.size - 1
        while (hi - lo > 1) { val mid = (lo + hi) ushr 1; if (s[mid] <= target) lo = mid else hi = mid }
        val t = if (s[hi] > s[lo]) (target - s[lo]) / (s[hi] - s[lo]) else 0.0
        return xs[lo] + t * (xs[hi] - xs[lo])
    }

    /** Point (x, y) de la feuille qui se projette en (px, py) : Newton 2D. */
    private fun backproject(m: Model, px: Double, py: Double, x0: Double, y0: Double): DoubleArray {
        var x = x0; var y = y0
        val f0 = DoubleArray(2); val fx = DoubleArray(2); val fy = DoubleArray(2)
        val e = 1e-6
        repeat(30) {
            m.proj(x, y, f0); f0[0] -= px; f0[1] -= py
            m.proj(x + e, y, fx); m.proj(x, y + e, fy)
            val a = (fx[0] - px - f0[0]) / e; val b = (fy[0] - px - f0[0]) / e
            val c = (fx[1] - py - f0[1]) / e; val d = (fy[1] - py - f0[1]) / e
            val det = a * d - b * c
            if (abs(det) < 1e-15) return doubleArrayOf(Double.NaN, Double.NaN)
            val dx = -(d * f0[0] - b * f0[1]) / det
            val dy = -(-c * f0[0] + a * f0[1]) / det
            x += dx; y += dy
            if (max(abs(dx), abs(dy)) < 1e-9) return doubleArrayOf(x, y)
        }
        return doubleArrayOf(x, y)
    }

    // ------------------------------------------------------------------ ajustement

    private class Fit(val g: DoubleArray, val y: DoubleArray, val x: DoubleArray, val rms: Double)

    /**
     * Levenberg-Marquardt sur : pose + forme (NG), hauteur de chaque ligne (ns), abscisse de chaque point (npt).
     * Les abscisses n'interviennent chacune que dans 2 résidus : on les élimine (complément de Schur)
     * et on ne résout qu'un petit système (NG + ns).
     */
    private fun adjust(spans: List<Array<DoubleArray>>, pw: Double, ph: Double, g0: DoubleArray): Fit? {
        val ns = spans.size
        val npt = spans.sumOf { it.size }
        val sid = IntArray(npt); val ox = DoubleArray(npt); val oy = DoubleArray(npt)
        run {
            var i = 0
            for ((s, span) in spans.withIndex()) for (p in span) { sid[i] = s; ox[i] = p[0]; oy[i] = p[1]; i++ }
        }
        // priors faibles : la page arrive déjà recadrée (4 coins d'équerre), donc peu inclinée
        val prior = DoubleArray(NG) { k ->
            when {
                k < 2 -> 1.0
                k < 6 -> 0.05
                k < 6 + NC -> 0.002
                else -> 0.01
            }
        }
        var g = g0.copyOf()
        // inverse de la projection plate de départ
        var xs = DoubleArray(npt) { ox[it] * g[5] / FOCAL - g[3] }
        var ys = DoubleArray(ns) { s -> spans[s].sumOf { it[1] } / spans[s].size * g[5] / FOCAL - g[4] }

        val tmp = DoubleArray(2)
        fun residuals(gg: DoubleArray, yy: DoubleArray, xx: DoubleArray, out: DoubleArray) {
            val m = Model(gg, pw, ph)
            for (i in 0 until npt) {
                m.proj(xx[i], yy[sid[i]], tmp)
                out[2 * i] = tmp[0] - ox[i]; out[2 * i + 1] = tmp[1] - oy[i]
            }
        }
        val r = DoubleArray(2 * npt)
        val r2 = DoubleArray(2 * npt)
        fun cost(gg: DoubleArray, yy: DoubleArray, xx: DoubleArray): Double {
            residuals(gg, yy, xx, r2)
            var c = 0.0
            for (v in r2) c += v * v
            for (k in 0 until NG) { val d = prior[k] * (gg[k] - g0[k]); c += d * d }
            return c
        }

        val eps = 1e-6
        val nz = NG + ns
        val a = DoubleArray(npt * 2 * NG)     // d résidu / d g
        val bY = DoubleArray(2 * npt)          // d résidu / d y(ligne)
        val cX = DoubleArray(2 * npt)          // d résidu / d x(point)
        val pert = DoubleArray(2 * npt)
        var mu = 1e-3
        var c = cost(g, ys, xs)

        for (iter in 0 until 60) {
            residuals(g, ys, xs, r)
            for (kk in 0 until NG) {
                val gg = g.copyOf(); gg[kk] += eps
                residuals(gg, ys, xs, pert)
                for (i in 0 until npt) {
                    a[(2 * i) * NG + kk] = (pert[2 * i] - r[2 * i]) / eps
                    a[(2 * i + 1) * NG + kk] = (pert[2 * i + 1] - r[2 * i + 1]) / eps
                }
            }
            run {
                val m = Model(g, pw, ph)
                for (i in 0 until npt) {
                    m.proj(xs[i], ys[sid[i]] + eps, tmp)
                    bY[2 * i] = (tmp[0] - ox[i] - r[2 * i]) / eps; bY[2 * i + 1] = (tmp[1] - oy[i] - r[2 * i + 1]) / eps
                    m.proj(xs[i] + eps, ys[sid[i]], tmp)
                    cX[2 * i] = (tmp[0] - ox[i] - r[2 * i]) / eps; cX[2 * i + 1] = (tmp[1] - oy[i] - r[2 * i + 1]) / eps
                }
            }
            // équations normales
            val hzz = Array(nz) { DoubleArray(nz) }
            val gz = DoubleArray(nz)
            val hzxG = DoubleArray(npt * NG); val hzxS = DoubleArray(npt)
            val hxx = DoubleArray(npt); val gx = DoubleArray(npt)
            for (i in 0 until npt) {
                val s = NG + sid[i]
                for (row in 0..1) {
                    val ri = r[2 * i + row]; val bi = bY[2 * i + row]; val ci = cX[2 * i + row]
                    val base = (2 * i + row) * NG
                    for (p in 0 until NG) {
                        val ap = a[base + p]
                        for (q in 0 until NG) hzz[p][q] += ap * a[base + q]
                        hzz[p][s] += ap * bi
                        gz[p] += ap * ri
                        hzxG[i * NG + p] += ap * ci
                    }
                    hzz[s][s] += bi * bi
                    gz[s] += bi * ri
                    hzxS[i] += bi * ci
                    hxx[i] += ci * ci
                    gx[i] += ci * ri
                }
            }
            for (p in 0 until NG) for (s in NG until nz) hzz[s][p] = hzz[p][s]
            for (k in 0 until NG) { hzz[k][k] += prior[k] * prior[k]; gz[k] += prior[k] * prior[k] * (g[k] - g0[k]) }

            var accepted = false
            var converged: Boolean
            while (true) {
                val m2 = Array(nz) { p -> DoubleArray(nz) { q -> hzz[p][q] } }
                for (p in 0 until nz) m2[p][p] += mu * (hzz[p][p] + 1e-9)
                val rhs = gz.copyOf()
                val hx = DoubleArray(npt) { hxx[it] * (1 + mu) + 1e-12 }
                for (i in 0 until npt) {
                    val inv = 1.0 / hx[i]; val s = NG + sid[i]; val bS = hzxS[i]
                    for (p in 0 until NG) {
                        val vp = hzxG[i * NG + p] * inv
                        for (q in 0 until NG) m2[p][q] -= vp * hzxG[i * NG + q]
                        m2[p][s] -= vp * bS; m2[s][p] -= vp * bS
                        rhs[p] -= vp * gx[i]
                    }
                    m2[s][s] -= bS * bS * inv
                    rhs[s] -= bS * inv * gx[i]
                }
                val dz = solve(m2, DoubleArray(nz) { -rhs[it] })
                if (dz == null) { mu *= 10; if (mu > 1e6) { converged = true; break }; continue }
                val g2 = DoubleArray(NG) { g[it] + dz[it] }
                val y2 = DoubleArray(ns) { ys[it] + dz[NG + it] }
                val x2 = DoubleArray(npt) { i ->
                    var dot = hzxS[i] * dz[NG + sid[i]]
                    for (p in 0 until NG) dot += hzxG[i * NG + p] * dz[p]
                    xs[i] - (gx[i] + dot) / hx[i]
                }
                val c2 = cost(g2, y2, x2)
                if (c2.isFinite() && c2 < c) {
                    converged = (c - c2) < 1e-10 * max(c, 1e-12) + 1e-14
                    g = g2; ys = y2; xs = x2; c = c2
                    mu = max(mu / 3, 1e-9)
                    accepted = true
                    break
                }
                mu *= 4
                if (mu > 1e6) { converged = true; break }
            }
            if (converged || !accepted) break
        }
        residuals(g, ys, xs, r)
        var ss = 0.0
        for (v in r) ss += v * v
        val rms = sqrt(ss / r.size)
        if (!rms.isFinite()) return null
        return Fit(g, ys, xs, rms)
    }

    /** Élimination de Gauss avec pivot partiel ; null si singulier. */
    private fun solve(m: Array<DoubleArray>, b: DoubleArray): DoubleArray? {
        val n = b.size
        for (col in 0 until n) {
            var piv = col
            for (rr in col + 1 until n) if (abs(m[rr][col]) > abs(m[piv][col])) piv = rr
            if (abs(m[piv][col]) < 1e-18) return null
            if (piv != col) {
                val t = m[col]; m[col] = m[piv]; m[piv] = t
                val tb = b[col]; b[col] = b[piv]; b[piv] = tb
            }
            val d = m[col][col]
            for (rr in col + 1 until n) {
                val f = m[rr][col] / d
                if (f == 0.0) continue
                for (cc in col until n) m[rr][cc] -= f * m[col][cc]
                b[rr] -= f * b[col]
            }
        }
        val x = DoubleArray(n)
        for (rr in n - 1 downTo 0) {
            var s = b[rr]
            for (cc in rr + 1 until n) s -= m[rr][cc] * x[cc]
            x[rr] = s / m[rr][rr]
        }
        return x
    }

    // ------------------------------------------------------------------ lignes de texte

    private class Blob(val x0: Int, val x1: Int, val h: Int, val slope: Double, val icpt: Double,
                       val xs: DoubleArray, val ys: DoubleArray) {
        fun y(x: Double) = slope * x + icpt
    }

    /** Lignes de texte -> points (x, y) le long de leur axe, en pixels de [gray]. */
    private fun textSpans(gray: Mat): List<Array<DoubleArray>> {
        val w = gray.cols(); val h = gray.rows()
        val bw = Mat()
        Imgproc.adaptiveThreshold(gray, bw, 255.0, Imgproc.ADAPTIVE_THRESH_MEAN_C, Imgproc.THRESH_BINARY_INV, 41, 18.0)
        // lettres -> mots
        Imgproc.dilate(bw, bw, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(max(9, w / 120).toDouble(), 1.0)))
        Imgproc.erode(bw, bw, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(1.0, 3.0)))
        val lab = Mat(); val stats = Mat(); val cent = Mat()
        val n = Imgproc.connectedComponentsWithStats(bw, lab, stats, cent, 8, CvType.CV_32S)
        bw.release(); cent.release()
        val labels = IntArray(w * h); lab.get(0, 0, labels); lab.release()
        val st = IntArray(5)
        val maxH = h * 0.035
        val blobs = ArrayList<Blob>()
        for (i in 1 until n) {
            stats.get(i, 0, st)
            val x = st[0]; val y = st[1]; val bwid = st[2]; val bh = st[3]
            if (bh > maxH || bh < 4 || bwid < 2 * bh || bwid < 15) continue
            val px = ArrayList<Double>(bwid); val py = ArrayList<Double>(bwid)
            for (cc in 0 until bwid) {
                var sum = 0.0; var cnt = 0
                for (rr in 0 until bh) if (labels[(y + rr) * w + x + cc] == i) { sum += rr; cnt++ }
                if (cnt > 0) { px.add((x + cc).toDouble()); py.add(y + sum / cnt) }
            }
            if (px.size < 8) continue
            // droite des moindres carrés
            val mx = px.average(); val my = py.average()
            var sxy = 0.0; var sxx = 0.0
            for (k in px.indices) { sxy += (px[k] - mx) * (py[k] - my); sxx += (px[k] - mx) * (px[k] - mx) }
            val slope = if (sxx > 0) sxy / sxx else 0.0
            if (abs(slope) > 0.35) continue
            blobs.add(Blob(x, x + bwid, bh, slope, my - slope * mx, px.toDoubleArray(), py.toDoubleArray()))
        }
        stats.release()

        // chaînage gauche -> droite des morceaux alignés
        blobs.sortBy { it.x0 }
        class Edge(val score: Double, val i: Int, val j: Int)
        val cand = ArrayList<Edge>()
        for (i in blobs.indices) {
            val a = blobs[i]
            for (j in blobs.indices) {
                val b = blobs[j]
                if (b.x0 > a.x1 + 3 * a.h) break
                if (i == j) continue
                val gap = (b.x0 - a.x1).toDouble()
                if (gap < -0.3 * min(a.x1 - a.x0, b.x1 - b.x0) || gap > 3.0 * max(a.h, b.h)) continue
                val dy = abs(a.y(a.x1.toDouble()) - b.y(b.x0.toDouble()))
                if (dy > 0.45 * max(a.h, b.h)) continue
                val ang = abs(atan(a.slope) - atan(b.slope))
                if (ang > Math.toRadians(10.0)) continue
                cand.add(Edge(max(gap, 0.0) + 4 * dy + 200 * ang, i, j))
            }
        }
        cand.sortBy { it.score }
        val next = IntArray(blobs.size) { -1 }; val prev = IntArray(blobs.size) { -1 }
        for (e in cand) {
            if (next[e.i] >= 0 || prev[e.j] >= 0) continue
            next[e.i] = e.j; prev[e.j] = e.i
        }

        val step = max(8, w / 70)
        val spans = ArrayList<Array<DoubleArray>>()
        val seen = BooleanArray(blobs.size)
        for (i in blobs.indices) {
            if (prev[i] >= 0) continue
            val xsAll = ArrayList<Double>(); val ysAll = ArrayList<Double>()
            var cur = i
            while (cur >= 0 && !seen[cur]) {
                seen[cur] = true
                blobs[cur].xs.forEach { xsAll.add(it) }; blobs[cur].ys.forEach { ysAll.add(it) }
                cur = next[cur]
            }
            if (xsAll.isEmpty()) continue
            val lo = xsAll.min(); val hi = xsAll.max()
            if (hi - lo < w * 0.15) continue
            // points régulièrement espacés : x moyen, y médian par tranche
            val nb = ((hi - lo) / step).toInt() + 1
            val bx = Array(nb) { ArrayList<Double>() }; val by = Array(nb) { ArrayList<Double>() }
            for (k in xsAll.indices) {
                val b = ((xsAll[k] - lo) / step).toInt().coerceIn(0, nb - 1)
                bx[b].add(xsAll[k]); by[b].add(ysAll[k])
            }
            val pts = ArrayList<DoubleArray>()
            for (b in 0 until nb) if (bx[b].size >= 3) {
                val sy = by[b].sorted()
                pts.add(doubleArrayOf(bx[b].average(), sy[sy.size / 2]))
            }
            if (pts.size >= 5) spans.add(pts.toTypedArray())
        }
        return spans
    }
}
