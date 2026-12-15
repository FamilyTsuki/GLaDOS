package fr.tsuki.glados

import android.content.Context

/** What the app remembers between launches (private to the app). */
class Settings(context: Context) {

    enum class Mic(val label: String) {
        /** Always listening; GLaDOS waits for her name (the wake word), as on the PC. */
        HANDS_FREE("Mains libres"),

        /** Only what is said while the talk button is held (screen, notification or earbuds). */
        PUSH_TO_TALK("Appui pour parler"),
    }

    enum class Output(val label: String) {
        VOICE("Voix"),

        /** Discreet: replies are only shown, never played. */
        TEXT("Texte"),
    }

    private val prefs = context.getSharedPreferences("glados", Context.MODE_PRIVATE)

    /** e.g. https://glados.example.com, without a trailing slash. */
    var serverUrl: String
        get() = prefs.getString("server_url", "") ?: ""
        set(value) = prefs.edit().putString("server_url", value.trimEnd('/')).apply()

    /** Value of the glados_console session cookie obtained by pairing. */
    var session: String
        get() = prefs.getString("session", "") ?: ""
        set(value) = prefs.edit().putString("session", value).apply()

    /** Cloudflare Access service token, sent on every request when set. */
    var accessClientId: String
        get() = prefs.getString("cf_client_id", "") ?: ""
        set(value) = prefs.edit().putString("cf_client_id", value.trim()).apply()

    var accessClientSecret: String
        get() = prefs.getString("cf_client_secret", "") ?: ""
        set(value) = prefs.edit().putString("cf_client_secret", value.trim()).apply()

    var mic: Mic
        get() = runCatching { Mic.valueOf(prefs.getString("mic", null)!!) }.getOrDefault(Mic.PUSH_TO_TALK)
        set(value) = prefs.edit().putString("mic", value.name).apply()

    var output: Output
        get() = runCatching { Output.valueOf(prefs.getString("output", null)!!) }.getOrDefault(Output.VOICE)
        set(value) = prefs.edit().putString("output", value.name).apply()

    /** Use the Bluetooth earbuds' microphone (call mode) instead of the phone's, when connected. */
    var earbudMic: Boolean
        get() = prefs.getBoolean("earbud_mic", true)
        set(value) = prefs.edit().putBoolean("earbud_mic", value).apply()

    /** The PC's MAC address, learned from /api/wake while it was on (or typed in). */
    var wakeMac: String
        get() = prefs.getString("wake_mac", "") ?: ""
        set(value) = prefs.edit().putString("wake_mac", value.trim()).apply()

    /** Broadcast address of the home network, e.g. 192.168.1.255. */
    var wakeBroadcast: String
        get() = prefs.getString("wake_broadcast", "") ?: ""
        set(value) = prefs.edit().putString("wake_broadcast", value.trim()).apply()

    /** Optional, to wake it from outside: the router's public address or DynDNS name, with :port if not 9. */
    var wakeRemoteHost: String
        get() = prefs.getString("wake_remote", "") ?: ""
        set(value) = prefs.edit().putString("wake_remote", value.trim()).apply()

    val paired: Boolean get() = serverUrl.isNotBlank() && session.isNotBlank()

    fun unpair() = prefs.edit().remove("session").apply()
}
