package fr.vonteniente.scanner

import java.text.Normalizer
import java.util.Calendar
import java.util.Locale

/** Une ligne de texte lue sur la page, avec sa position (pixels). */
data class OcrLine(val text: String, val top: Int, val height: Int)

/**
 * Propose un nom de document à partir du texte de la première page :
 * « type – émetteur – date », par exemple « Ordonnance – Dr Martin – 05-12-2026 ».
 * Tout se passe sur le téléphone, par mots-clés (français et anglais).
 * Renvoie null si rien d'utile n'est trouvé (le nom par défaut est alors gardé).
 */
object DocNamer {

    private class Kind(val fr: String, val en: String, val keysFr: List<String>, val keysEn: List<String>)

    // Ordre = priorité (le plus précis d'abord).
    private val kinds = listOf(
        Kind("Arrêt de travail", "Sick note", listOf("avis d'arret de travail", "arret de travail"), listOf("sick note", "fit note")),
        Kind("Ordonnance", "Prescription", listOf("ordonnance"), listOf("prescription")),
        Kind("Fiche de paie", "Payslip", listOf("bulletin de paie", "bulletin de salaire", "fiche de paie"), listOf("payslip", "pay slip", "pay stub")),
        Kind("Avis d'imposition", "Tax notice", listOf("avis d'imposition", "impot sur le revenu"), listOf("tax notice", "tax return")),
        Kind("Quittance de loyer", "Rent receipt", listOf("quittance de loyer"), listOf("rent receipt")),
        Kind("Relevé de compte", "Bank statement", listOf("releve de compte", "releve bancaire"), listOf("bank statement", "account statement")),
        Kind("Facture", "Invoice", listOf("facture"), listOf("invoice")),
        Kind("Devis", "Quote", listOf("devis"), listOf("quotation", "estimate")),
        Kind("Contrat", "Contract", listOf("contrat de travail", "contrat"), listOf("contract", "agreement")),
        Kind("Bail", "Lease", listOf("contrat de location", "bail"), listOf("lease")),
        Kind("Attestation", "Certificate", listOf("attestation"), listOf("certificate of", "attestation")),
        Kind("Certificat", "Certificate", listOf("certificat"), listOf("certificate")),
        Kind("Convocation", "Notice to attend", listOf("convocation"), listOf("summons", "notice to attend")),
        Kind("Compte rendu", "Report", listOf("compte rendu", "compte-rendu"), listOf("medical report")),
        Kind("Reçu", "Receipt", listOf("recu", "ticket de caisse"), listOf("receipt")),
    )

    // Émetteurs fréquents (forme affichée ; recherche sans accents ni majuscules).
    private val issuers = listOf(
        "France Travail", "Pôle emploi", "Assurance Maladie", "Ameli", "CPAM", "CAF", "MSA", "URSSAF", "Impots.gouv",
        "Finances publiques", "La Poste", "EDF", "Engie", "TotalEnergies", "Veolia", "Orange", "SFR", "Free", "Bouygues Telecom",
        "Crédit Agricole", "Caisse d'Epargne", "Banque Populaire", "BNP Paribas", "Société Générale", "LCL", "La Banque Postale",
        "Crédit Mutuel", "Boursorama", "Préfecture", "Mairie", "Amazon", "SNCF", "Mutuelle", "Allianz", "AXA", "MAIF", "MACIF", "Groupama",
    )

    private val months = mapOf(
        "janvier" to 1, "fevrier" to 2, "mars" to 3, "avril" to 4, "mai" to 5, "juin" to 6, "juillet" to 7,
        "aout" to 8, "septembre" to 9, "octobre" to 10, "novembre" to 11, "decembre" to 12,
        "january" to 1, "february" to 2, "march" to 3, "april" to 4, "may" to 5, "june" to 6, "july" to 7,
        "august" to 8, "september" to 9, "october" to 10, "november" to 11, "december" to 12,
    )

    fun name(lines: List<OcrLine>, pageHeight: Int, now: Calendar = Calendar.getInstance()): String? {
        if (lines.isEmpty()) return null
        val sorted = lines.sortedBy { it.top }
        val norm = sorted.map { plain(it.text) }
        val all = norm.joinToString("\n")

        // 1. type : mot-clé connu, sinon « Objet : … », sinon titre en gros caractères
        val squashed = squash(all)
        var kind: String? = null
        loop@ for (k in kinds) {
            for (key in k.keysFr) if (has(all, squashed, key)) { kind = k.fr; break@loop }
            for (key in k.keysEn) if (has(all, squashed, key)) { kind = k.en; break@loop }
        }
        if (kind == null) kind = subject(sorted, norm)
        if (kind == null) kind = title(sorted, norm, pageHeight)

        // 2. émetteur : médecin, sinon l'organisme connu placé le plus haut sur la page
        val issuer = doctor(sorted) ?: issuers.filter { it != "La Poste" }
            .mapNotNull { org -> norm.indexOfFirst { has(it, squash(it), plain(org)) }.takeIf { it >= 0 }?.let { org to it } }
            .minByOrNull { it.second }?.first
            ?: "La Poste".takeIf { has(all, squashed, "la poste") && !has(all, squashed, "affranchi") }   // souvent un simple tampon postal

        // 3. date du document
        val date = date(sorted, norm, pageHeight, now)

        if (kind == null && issuer == null) return null
        val who = issuer?.takeIf { kind == null || !plain(kind).contains(plain(it)) }
        // la date reste entière : on raccourcit le reste si besoin
        val tail = listOfNotNull(who, date).joinToString(" – ")
        val room = 70 - tail.length - 3
        val head = kind?.let { if (it.length > room) it.take(maxOf(room - 1, 10)).trimEnd() + "…" else it }
        return listOfNotNull(head, tail.ifEmpty { null }).joinToString(" – ").trim()
    }

    /**
     * Mot-clé présent ? Recherche par mots entiers ; pour les mots-clés longs, aussi sans espaces
     * (le texte lu colle parfois les mots : « arretdetravail »).
     */
    private fun has(text: String, squashed: String, key: String): Boolean {
        if (Regex("\\b" + Regex.escape(key) + "\\b").containsMatchIn(text)) return true
        val k = squash(key)
        return k.length >= 8 && squashed.contains(k)
    }

    private fun squash(s: String) = s.replace(Regex("[\\s'’-]+"), "")

    // ---------- type

    /** « Objet : Décision de … » -> « Décision de … » (courriers administratifs). */
    private fun subject(lines: List<OcrLine>, norm: List<String>): String? {
        for ((i, n) in norm.withIndex()) {
            val m = Regex("^\\s*(objet|subject|re)\\s*[:：]\\s*(.+)").find(n) ?: continue
            val raw = lines[i].text
            val start = raw.indexOf(':').let { if (it < 0) raw.indexOf('：') else it }
            val text = (if (start >= 0) raw.substring(start + 1) else m.groupValues[2]).trim()
            if (text.length >= 4) return shorten(text)
        }
        // « Demande de … », « Demande d'évaluation … » : souvent le titre d'un courrier
        for ((i, n) in norm.withIndex()) {
            if (Regex("^\\s*(demande|request|lettre de|letter of)\\b").containsMatchIn(n) && n.length in 12..120)
                return shorten(lines[i].text.trim())
        }
        return null
    }

    /** Plus grande ligne de texte dans le haut de la page, si elle ressemble à un titre. */
    private fun title(lines: List<OcrLine>, norm: List<String>, pageHeight: Int): String? {
        val median = lines.map { it.height }.sorted()[lines.size / 2]
        val skip = listOf("republique francaise", "liberte", "egalite", "fraternite", "page ", "dr ", "dr.", "docteur") +
            issuers.map { plain(it) }
        return lines.indices
            .filter { lines[it].top < pageHeight * 0.45 }
            .filter { lines[it].height >= median * 1.6 }
            .filter { !DOCTOR_LINE.containsMatchIn(lines[it].text) }        // en-tête « Dr Untel », pas un titre
            .filter { i -> norm[i].count { it.isLetter() } >= 4 && skip.none { norm[i].startsWith(it) || norm[i].contains(" $it") || norm[i] == it.trim() } }
            .maxByOrNull { lines[it].height }
            ?.let { shorten(capitalize(lines[it].text.trim())) }
    }

    private val DOCTOR_LINE = Regex("^\\s*(?:(?:dr|docteur|doctor)\\b|dr\\.?\\s*[A-Z])", RegexOption.IGNORE_CASE)

    private fun shorten(s: String): String {
        val clean = s.replace(Regex("\\s+"), " ").trim().trimEnd('.', ',', ';', ':')
        if (clean.length <= 45) return clean
        val cut = clean.take(45)
        return cut.substring(0, cut.lastIndexOf(' ').takeIf { it > 20 } ?: 45).trimEnd(',', ' ') + "…"
    }

    /** « ORDONNANCE » -> « Ordonnance » ; les titres déjà en casse mixte sont gardés. */
    private fun capitalize(s: String): String =
        if (s.any { it.isLowerCase() }) s
        else s.lowercase(Locale.FRENCH).replaceFirstChar { it.titlecase(Locale.FRENCH) }

    // ---------- émetteur

    private fun doctor(lines: List<OcrLine>): String? {
        val re = Regex("\\b(?:Dr|DR|Docteur|DOCTEUR|Doctor)\\.?\\s*((?:[A-ZÀ-Ý][\\p{L}'-]+)(?:\\s+[A-ZÀ-Ý][\\p{L}'-]+){0,3})")
        for (l in lines) {
            val m = re.find(l.text) ?: continue
            // nom de famille = mots tout en majuscules (« ARANGO HURTADO »), sinon le dernier mot
            val words = m.groupValues[1].split(" ")
            val upper = words.filter { w -> w.length > 1 && w.all { !it.isLetter() || it.isUpperCase() } }
            val family = (if (upper.isNotEmpty()) upper.take(2) else listOf(words.last()))
                .joinToString(" ") { w -> w.lowercase(Locale.FRENCH).replaceFirstChar { it.titlecase(Locale.FRENCH) } }
            return "Dr $family"
        }
        return null
    }

    // ---------- date

    private fun date(lines: List<OcrLine>, norm: List<String>, pageHeight: Int, now: Calendar): String? {
        val year = now.get(Calendar.YEAR)
        val numeric = Regex("\\b(\\d{1,2})[/.\\-](\\d{1,2})[/.\\-](\\d{4}|\\d{2})\\b")
        val written = Regex("(\\d{1,2})(?:er)?\\s*(" + months.keys.joinToString("|") + ")\\s*(\\d{4})\\b")
        val writtenEn = Regex("\\b(" + months.keys.joinToString("|") + ")\\s*(\\d{1,2})(?:st|nd|rd|th)?,?\\s+(\\d{4})\\b")
        val ignore = listOf("naissance", "ne le", "nee le", "birth", "dob", "valable", "expire", "echeance", "depuis le")

        data class Found(val d: Int, val m: Int, val y: Int, val score: Int)
        val found = ArrayList<Found>()
        for ((i, n) in norm.withIndex()) {
            if (ignore.any { n.contains(it) }) continue
            val top = lines[i].top < pageHeight * 0.45
            var bonus = if (top) 2 else 0
            if (Regex("(\\ble\\s*\\d|fait a|\\bdate|\\bdu\\s*\\d)").containsMatchIn(n)) bonus += 1
            numeric.findAll(n).forEach {
                var y = it.groupValues[3].toInt(); if (y < 100) y += 2000
                found.add(Found(it.groupValues[1].toInt(), it.groupValues[2].toInt(), y, bonus))
            }
            written.findAll(n).forEach {
                found.add(Found(it.groupValues[1].toInt(), months[it.groupValues[2]]!!, it.groupValues[3].toInt(), bonus + 1))
            }
            writtenEn.findAll(n).forEach {
                found.add(Found(it.groupValues[2].toInt(), months[it.groupValues[1]]!!, it.groupValues[3].toInt(), bonus + 1))
            }
        }
        val best = found
            .filter { it.d in 1..31 && it.m in 1..12 && it.y in 1990..year + 1 }
            .maxByOrNull { it.score * 10_000_000 + it.y * 10_000 + it.m * 100 + it.d } ?: return null
        return String.format(Locale.US, "%02d-%02d-%04d", best.d, best.m, best.y)
    }

    // ---------- outils

    /** Minuscules sans accents, apostrophes unifiées. */
    fun plain(s: String): String =
        Normalizer.normalize(s.lowercase(Locale.ROOT), Normalizer.Form.NFD)
            .replace(Regex("\\p{Mn}+"), "")
            .replace('’', '\'').replace('`', '\'')

    private fun isEnglish(all: String): Boolean {
        val en = Regex("\\b(the|and|of|to|your|dear|please)\\b").findAll(all).count()
        val fr = Regex("\\b(le|la|les|et|de|des|vous|votre|madame|monsieur)\\b").findAll(all).count()
        return en > fr
    }
}
