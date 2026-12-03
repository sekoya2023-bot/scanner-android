package fr.vonteniente.scanner

import android.content.Context
import android.graphics.BitmapFactory
import android.net.Uri
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.util.concurrent.TimeUnit
import kotlin.math.max

/**
 * Lecture du texte d'une page (reconnaissance de texte Google, sur le téléphone, hors ligne).
 * À appeler hors du fil principal. Renvoie les lignes et la hauteur de l'image, ou null.
 */
object Ocr {

    fun read(context: Context, uri: Uri): Pair<List<OcrLine>, Int>? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        if (bounds.outWidth <= 0) return null
        // ~2000 px de côté : assez pour lire, rapide à analyser
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 2000) sample *= 2
        val bmp = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: return null
        val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
        return try {
            val text = Tasks.await(recognizer.process(InputImage.fromBitmap(bmp, 0)), 12, TimeUnit.SECONDS)
            val lines = text.textBlocks.flatMap { it.lines }.mapNotNull { l ->
                l.boundingBox?.let { OcrLine(l.text, it.top, it.height()) }
            }
            lines to bmp.height
        } catch (e: Exception) {
            null            // modèle pas encore téléchargé, délai dépassé… : on garde le nom par défaut
        } finally {
            recognizer.close()
            bmp.recycle()
        }
    }
}
