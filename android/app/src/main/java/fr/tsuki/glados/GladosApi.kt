package fr.tsuki.glados

import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit

/** HTTP and WebSocket access to the GLaDOS console, through the Cloudflare tunnel or the LAN. */
class GladosApi(private val settings: Settings) {

    class ApiException(message: String) : IOException(message)

    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(150, TimeUnit.SECONDS) // /api/chat waits for her whole reply
        .pingInterval(20, TimeUnit.SECONDS)
        .followRedirects(false)
        .build()

    private fun Request.Builder.auth(): Request.Builder = apply {
        if (settings.session.isNotBlank()) header("Cookie", "glados_console=${settings.session}")
        if (settings.accessClientId.isNotBlank()) {
            header("CF-Access-Client-Id", settings.accessClientId)
            header("CF-Access-Client-Secret", settings.accessClientSecret)
        }
        // The console refuses cross-origin changes; it compares Origin with Host.
        header("Origin", settings.serverUrl)
    }

    /**
     * Exchange the link printed by `glados pair` (https://host/?token=...) for a session.
     * Blocking: call from a background thread.
     */
    fun pair(link: String) {
        val url = link.trim().toHttpUrlOrNull() ?: throw ApiException("Ce n'est pas un lien valide.")
        if (url.scheme != "https") throw ApiException("Le lien doit commencer par https://")
        url.queryParameter("token") ?: throw ApiException("Le lien ne contient pas de token=…")
        val base = url.newBuilder().encodedPath("/").query(null).build().toString().trimEnd('/')
        settings.serverUrl = base
        settings.unpair()
        val request = Request.Builder().url(url).auth().get().build()
        client.newCall(request).execute().use { response ->
            val cookie = response.headers("Set-Cookie")
                .firstOrNull { it.startsWith("glados_console=") }
                ?.substringAfter("=")?.substringBefore(";")
            when {
                cookie != null -> settings.session = cookie
                response.code == 403 && response.header("Cf-Ray") != null && response.header("Server") == "cloudflare" ->
                    throw ApiException("Cloudflare Access a refusé l'accès : vérifie le jeton de service.")
                response.code == 403 -> throw ApiException("Lien d'appairage invalide ou expiré (glados pair --reset ?).")
                response.isRedirect && response.header("Location").orEmpty().contains("cloudflareaccess") ->
                    throw ApiException("Cloudflare Access demande une connexion : ajoute le jeton de service.")
                else -> throw ApiException("Réponse inattendue du serveur (${response.code}).")
            }
        }
    }

    /** Send a typed message and wait for her reply text. Blocking. */
    fun chat(text: String): String {
        val body = JSONObject().put("text", text).put("timeout", 120).toString()
            .toRequestBody("application/json".toMediaType())
        val request = Request.Builder().url("${settings.serverUrl}/api/chat").auth().post(body).build()
        client.newCall(request).execute().use { response ->
            val payload = runCatching { JSONObject(response.body?.string().orEmpty()) }.getOrNull()
            if (response.code == 401) throw ApiException("Appareil déconnecté : refais l'appairage.")
            if (!response.isSuccessful) {
                throw ApiException(payload?.optString("error")?.ifBlank { null } ?: "Erreur ${response.code}")
            }
            return payload?.optString("reply").orEmpty()
        }
    }

    /** Remember what Wake-on-LAN needs (MAC, broadcast), while the PC can still tell us. Blocking. */
    fun learnWakeTarget() {
        val request = Request.Builder().url("${settings.serverUrl}/api/wake").auth().get().build()
        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) return
            val payload = runCatching { JSONObject(response.body?.string().orEmpty()) }.getOrNull() ?: return
            if (!payload.optBoolean("available")) return
            payload.optString("mac").takeIf { WakeOnLan.parseMac(it) != null }?.let { settings.wakeMac = it }
            payload.optString("broadcast").takeIf { it.isNotBlank() }?.let { settings.wakeBroadcast = it }
        }
    }

    /** Become GLaDOS's microphone and speaker (see webapp /api/audio/remote). */
    fun openAudio(listener: WebSocketListener): WebSocket {
        val wsUrl = settings.serverUrl.replaceFirst("https://", "wss://").replaceFirst("http://", "ws://")
        val request = Request.Builder().url("$wsUrl/api/audio/remote").auth()
            .header("User-Agent", "GLaDOS-Android Mobile")
            .build()
        return client.newWebSocket(request, listener)
    }

    companion object {
        fun describe(error: Throwable): String = when (error) {
            is ApiException -> error.message.orEmpty()
            is java.net.UnknownHostException -> "Pas de réseau, ou adresse inconnue."
            is java.net.SocketTimeoutException -> "GLaDOS ne répond pas (PC éteint ?)."
            is java.net.ConnectException -> "Connexion refusée (GLaDOS est-elle lancée ?)."
            else -> error.message ?: error.javaClass.simpleName
        }
    }
}
