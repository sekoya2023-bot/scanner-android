package fr.vonteniente.scanner

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import android.view.animation.LinearInterpolator
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

/** Petite pluie de confettis (aux couleurs de l'appli), lancée quand un scan est enregistré. */
class ConfettiView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    private class Bit(
        var x: Float, var y: Float, var vx: Float, var vy: Float,
        var rot: Float, val vr: Float, val w: Float, val h: Float, val color: Int
    )

    private val colors = intArrayOf(0xFF6D3BFF.toInt(), 0xFFF0357F.toInt(), 0xFFFFFFFF.toInt(), 0xFFFFC94D.toInt(), 0xFF3DD9FF.toInt())
    private val bits = ArrayList<Bit>()
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var anim: ValueAnimator? = null
    private var last = 0L

    init { isClickable = false; isFocusable = false }

    /** Lance une salve depuis le point (cx, cy) de la vue (par défaut : haut du centre). */
    fun burst(cx: Float = width / 2f, cy: Float = height * 0.28f) {
        if (width == 0) return
        val d = resources.displayMetrics.density
        repeat(70) {
            val a = Random.nextDouble(-Math.PI, 0.0).toFloat()           // vers le haut
            val speed = Random.nextFloat() * 900f * d / 1.6f + 250f * d
            bits.add(Bit(
                cx, cy, cos(a) * speed, sin(a) * speed,
                Random.nextFloat() * 360f, (Random.nextFloat() - 0.5f) * 720f,
                (4 + Random.nextFloat() * 5) * d, (8 + Random.nextFloat() * 8) * d,
                colors[Random.nextInt(colors.size)]
            ))
        }
        if (anim?.isRunning == true) return
        last = System.nanoTime()
        anim = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 2600
            interpolator = LinearInterpolator()
            addUpdateListener { step() }
            start()
        }
    }

    private fun step() {
        val now = System.nanoTime()
        val dt = ((now - last) / 1e9f).coerceAtMost(0.05f)
        last = now
        val g = 1500f * resources.displayMetrics.density / 1.6f
        val it = bits.iterator()
        while (it.hasNext()) {
            val b = it.next()
            b.vy += g * dt
            b.vx *= 0.985f; b.vy *= 0.985f
            b.x += b.vx * dt; b.y += b.vy * dt
            b.rot += b.vr * dt
            if (b.y > height + 40) it.remove()
        }
        invalidate()
        if (bits.isEmpty()) anim?.cancel()
    }

    override fun onDraw(canvas: Canvas) {
        for (b in bits) {
            paint.color = b.color
            canvas.save()
            canvas.translate(b.x, b.y)
            canvas.rotate(b.rot)
            canvas.drawRoundRect(-b.w / 2, -b.h / 2, b.w / 2, b.h / 2, b.w / 3, b.w / 3, paint)
            canvas.restore()
        }
    }

    override fun onDetachedFromWindow() {
        anim?.cancel()
        super.onDetachedFromWindow()
    }
}
