package fr.tsuki.glados

import android.Manifest
import android.annotation.SuppressLint
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.ToneGenerator
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import android.view.KeyEvent
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.IntentCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleService
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors

/**
 * Foreground service: the phone becomes GLaDOS's microphone and speaker, screen off, in a pocket.
 * Talks the protocol of the console's /api/audio/remote WebSocket (16 kHz int16 PCM both ways).
 */
class VoiceService : LifecycleService() {

    private val main = Handler(Looper.getMainLooper())
    private lateinit var settings: Settings
    private lateinit var api: GladosApi
    private lateinit var audio: AudioManager
    private var session: MediaSession? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var tones: ToneGenerator? = null

    @Volatile private var socket: WebSocket? = null
    @Volatile private var running = false
    @Volatile private var open = false
    @Volatile private var mic = Settings.Mic.PUSH_TO_TALK
    @Volatile private var output = Settings.Output.VOICE
    @Volatile private var pttHeld = false
    @Volatile private var tailFrames = 0
    @Volatile private var callMode = false
    private var pttStartedAt = 0L
    private var lastToggleAt = 0L
    private var attempts = 0
    private var lastReply = ""

    // The reply announced by "play16:<track>:<rate>" arrives in the next binary frame.
    @Volatile private var pending: Pair<Int, Int>? = null
    private val player = Executors.newSingleThreadExecutor()
    @Volatile private var playGeneration = 0
    @Volatile private var playing = false
    private var recorderThread: Thread? = null

    override fun onCreate() {
        super.onCreate()
        settings = Settings(this)
        api = GladosApi(settings)
        audio = getSystemService(AudioManager::class.java)
        instance = this
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        when (intent?.action) {
            ACTION_STOP -> { stopSelf(); return START_NOT_STICKY }
            ACTION_TOGGLE_TALK -> { toggleTalk(); return START_NOT_STICKY }
            ACTION_TOGGLE_OUTPUT -> {
                setOutput(if (output == Settings.Output.VOICE) Settings.Output.TEXT else Settings.Output.VOICE)
                return START_NOT_STICKY
            }
        }
        if (running) return START_NOT_STICKY

        val micGranted = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        if (!micGranted || !settings.paired) {
            AppState.setError(if (!micGranted) "Permission micro refusée." else "Appaire d'abord l'application.")
            stopSelf()
            return START_NOT_STICKY
        }
        mic = settings.mic
        output = settings.output
        running = true
        startInForeground()
        wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "glados:voice").apply { acquire(WAKE_LOCK_MS) }
        useEarbudMic(settings.earbudMic)
        startMediaSession()
        startRecorder()
        connect()
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        running = false
        instance = null
        main.removeCallbacksAndMessages(null)
        socket?.close(1000, "stop")
        socket = null
        stopPlayback()
        player.shutdownNow()
        recorderThread?.interrupt()
        session?.release()
        tones?.release()
        useEarbudMic(false)
        wakeLock?.takeIf { it.isHeld }?.release()
        AppState.setStatus(AppState.Status.STOPPED)
        super.onDestroy()
    }

    // ------------------------------------------------------------------ controls

    /** Screen button: held down / released. */
    fun setTalking(down: Boolean) {
        main.post { talking(down) }
    }

    private fun talking(down: Boolean) {
        if (down == pttHeld) return
        pttHeld = down
        if (down) {
            pttStartedAt = SystemClock.elapsedRealtime()
            stopPlayback() // Talking over her cuts her off, as on the PC.
            socket?.send("ptt:down")
            beep(ToneGenerator.TONE_PROP_BEEP)
            // A forgotten toggle (earbuds) must not leave the microphone open.
            main.postDelayed({
                if (pttHeld && SystemClock.elapsedRealtime() - pttStartedAt >= MAX_TALK_MS) talking(false)
            }, MAX_TALK_MS)
        } else {
            tailFrames = TAIL_FRAMES // Trailing silence lets the server's VAD close the utterance now.
            socket?.send("ptt:up")
            beep(ToneGenerator.TONE_PROP_ACK)
        }
        refresh()
    }

    /** Earbud or notification button: one press starts, the next one sends. */
    fun toggleTalk() {
        val now = SystemClock.elapsedRealtime()
        if (now - lastToggleAt < 400) return // Some earbuds deliver one press twice.
        lastToggleAt = now
        talking(!pttHeld)
    }

    fun setMic(value: Settings.Mic) {
        settings.mic = value
        mic = value
        refresh()
    }

    fun setOutput(value: Settings.Output) {
        settings.output = value
        output = value
        if (value == Settings.Output.TEXT) stopPlayback()
        refresh()
    }

    // ---------------------------------------------------------------- connection

    private fun connect() {
        if (!running) return
        AppState.setStatus(AppState.Status.CONNECTING)
        socket = api.openAudio(object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                main.post {
                    if (webSocket !== socket) return@post
                    open = true
                    attempts = 0
                    AppState.setError(null)
                    refresh()
                    ping(webSocket)
                    // While the PC is on, learn how to wake it later.
                    Thread { runCatching { api.learnWakeTarget() } }.start()
                }
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                if (webSocket !== socket) return
                when {
                    text.startsWith("say:") -> {
                        val reply = text.substringAfter(':').substringAfter(':')
                        main.post { lastReply = reply; AppState.add(fromMe = false, text = reply); refresh() }
                    }
                    // What she understood from the phone's microphone (typed messages are already shown).
                    text.startsWith("heard:") -> main.post { AppState.add(fromMe = true, text = text.removePrefix("heard:")) }
                    text.startsWith("play16:") -> {
                        val parts = text.split(':')
                        pending = parts.getOrNull(1)?.toIntOrNull()?.let { track ->
                            track to (parts.getOrNull(2)?.toIntOrNull() ?: SAMPLE_RATE)
                        }
                    }
                    text == "stop" -> stopPlayback()
                    text == "replaced" -> main.post {
                        AppState.setError("Un autre appareil a pris le micro de GLaDOS.")
                        stopSelf()
                    }
                }
            }

            override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                if (webSocket !== socket) return
                val announced = pending ?: return
                pending = null
                play(webSocket, announced.first, announced.second, bytes.toByteArray())
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                main.post { lost(webSocket, response?.code, t) }
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                main.post { lost(webSocket, null, null) }
            }
        })
    }

    private fun ping(webSocket: WebSocket) {
        if (webSocket !== socket || !open) return
        webSocket.send("ping") // The console drops a phone that stays silent for 10 s.
        main.postDelayed({ ping(webSocket) }, PING_MS)
    }

    private fun lost(webSocket: WebSocket, code: Int?, error: Throwable?) {
        if (webSocket !== socket || !running) return
        open = false
        socket = null
        stopPlayback()
        when (code) {
            401 -> {
                settings.unpair()
                AppState.setError("Appareil déconnecté par GLaDOS : refais l'appairage.")
                stopSelf()
                return
            }
            403 -> AppState.setError("Accès refusé (Cloudflare Access ou origine).")
            404 -> AppState.setError("L'audio à distance est désactivé sur le PC (webapp.remote_audio).")
            else -> if (error != null) AppState.setError(GladosApi.describe(error))
        }
        AppState.setStatus(AppState.Status.CONNECTING)
        attempts++
        val delay = minOf(30_000L, 1_000L shl minOf(attempts, 5))
        Log.i(TAG, "Connection lost ($code, ${error?.message}); retry in $delay ms")
        main.postDelayed(::connect, delay)
    }

    // -------------------------------------------------------------------- audio in

    @SuppressLint("MissingPermission") // Checked in onStartCommand.
    private fun startRecorder() {
        recorderThread = Thread({
            val minimum = AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            val recorder = AudioRecord(
                MediaRecorder.AudioSource.VOICE_COMMUNICATION, // Echo cancellation against her own voice.
                SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
                maxOf(minimum, FRAME_SAMPLES * 2 * 4),
            )
            if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                main.post { AppState.setError("Micro indisponible."); stopSelf() }
                return@Thread
            }
            if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(recorder.audioSessionId)?.enabled = true
            if (NoiseSuppressor.isAvailable()) NoiseSuppressor.create(recorder.audioSessionId)?.enabled = true
            val frame = ShortArray(FRAME_SAMPLES)
            val bytes = ByteBuffer.allocate(FRAME_SAMPLES * 2).order(ByteOrder.LITTLE_ENDIAN)
            recorder.startRecording()
            try {
                while (running && !Thread.currentThread().isInterrupted) {
                    val read = recorder.read(frame, 0, frame.size)
                    if (read <= 0) continue
                    val live = mic == Settings.Mic.HANDS_FREE || pttHeld
                    val silence = !live && tailFrames > 0
                    if (!live && !silence) continue
                    if (silence) tailFrames--
                    val ws = socket ?: continue
                    if (!open) continue
                    bytes.clear()
                    for (i in 0 until read) bytes.putShort(if (silence) 0 else frame[i])
                    ws.send(bytes.array().toByteString(0, read * 2))
                }
            } finally {
                recorder.stop()
                recorder.release()
            }
        }, "GladosMic").apply { start() }
    }

    /** Route the microphone (and her voice) through Bluetooth earbuds, in call mode, when present. */
    private fun useEarbudMic(enable: Boolean) {
        if (enable) {
            val earbuds = audio.availableCommunicationDevices.firstOrNull {
                it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO || it.type == AudioDeviceInfo.TYPE_BLE_HEADSET
            } ?: return
            audio.mode = AudioManager.MODE_IN_COMMUNICATION
            callMode = audio.setCommunicationDevice(earbuds)
            if (!callMode) audio.mode = AudioManager.MODE_NORMAL
        } else if (callMode) {
            audio.clearCommunicationDevice()
            audio.mode = AudioManager.MODE_NORMAL
            callMode = false
        }
    }

    // ------------------------------------------------------------------- audio out

    private fun play(webSocket: WebSocket, track: Int, rate: Int, pcm: ByteArray) {
        if (output == Settings.Output.TEXT || pcm.isEmpty()) {
            webSocket.send("played:$track") // Discreet mode: shown, never played.
            return
        }
        val generation = ++playGeneration
        playing = true
        main.post(::refresh)
        player.execute {
            val usage = if (callMode) AudioAttributes.USAGE_VOICE_COMMUNICATION else AudioAttributes.USAGE_ASSISTANT
            val track16 = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder().setUsage(usage).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()
                )
                .setAudioFormat(
                    AudioFormat.Builder().setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build()
                )
                .setTransferMode(AudioTrack.MODE_STREAM)
                .setBufferSizeInBytes(maxOf(AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT), 8192))
                .build()
            try {
                track16.play()
                var offset = 0
                while (offset < pcm.size && generation == playGeneration) {
                    val written = track16.write(pcm, offset, minOf(4096, pcm.size - offset))
                    if (written <= 0) break
                    offset += written
                }
                val frames = pcm.size / 2
                while (generation == playGeneration && track16.playbackHeadPosition < frames) Thread.sleep(20)
                if (generation == playGeneration) webSocket.send("played:$track")
            } catch (_: InterruptedException) {
            } finally {
                track16.release()
                if (generation == playGeneration) {
                    playing = false
                    main.post(::refresh)
                }
            }
        }
    }

    private fun stopPlayback() {
        playGeneration++
        if (playing) {
            playing = false
            main.post(::refresh)
        }
    }

    private fun beep(tone: Int) {
        val stream = if (callMode) AudioManager.STREAM_VOICE_CALL else AudioManager.STREAM_MUSIC
        val generator = tones ?: runCatching { ToneGenerator(stream, 60) }.getOrNull()?.also { tones = it }
        generator?.startTone(tone, 120)
    }

    // ---------------------------------------------------------------- buttons / UI

    private fun startMediaSession() {
        session = MediaSession(this, "GLaDOS").apply {
            setCallback(object : MediaSession.Callback() {
                override fun onMediaButtonEvent(intent: Intent): Boolean {
                    val event = IntentCompat.getParcelableExtra(intent, Intent.EXTRA_KEY_EVENT, KeyEvent::class.java)
                        ?: return super.onMediaButtonEvent(intent)
                    if (event.keyCode !in TALK_KEYS) return super.onMediaButtonEvent(intent)
                    if (event.action == KeyEvent.ACTION_DOWN && event.repeatCount == 0) main.post(::toggleTalk)
                    return true
                }

                override fun onPlay() {
                    main.post(::toggleTalk)
                }

                override fun onPause() {
                    main.post(::toggleTalk)
                }
            })
            setPlaybackState(
                PlaybackState.Builder()
                    .setActions(PlaybackState.ACTION_PLAY_PAUSE or PlaybackState.ACTION_PLAY or PlaybackState.ACTION_PAUSE)
                    .setState(PlaybackState.STATE_PLAYING, 0, 1f)
                    .build()
            )
            isActive = true
        }
    }

    private fun refresh() {
        if (!running) return
        AppState.setStatus(
            when {
                !open -> AppState.Status.CONNECTING
                pttHeld -> AppState.Status.TALKING
                playing -> AppState.Status.SPEAKING
                else -> AppState.Status.LISTENING
            }
        )
        getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, notification())
    }

    private fun notification(): android.app.Notification {
        fun action(code: Int, action: String) = PendingIntent.getService(
            this, code, Intent(this, VoiceService::class.java).setAction(action),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val openApp = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val status = AppState.state.value.status.label + " · " + mic.label + " · " + output.label
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_glados)
            .setContentTitle(status)
            .setContentText(lastReply.ifBlank { "Appuie sur le bouton des écouteurs pour parler." })
            .setStyle(NotificationCompat.BigTextStyle().bigText(lastReply.ifBlank { null }))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setContentIntent(openApp)
            .addAction(0, if (pttHeld) "Envoyer" else "Parler", action(1, ACTION_TOGGLE_TALK))
            .addAction(0, if (output == Settings.Output.VOICE) "Mode texte" else "Mode voix", action(2, ACTION_TOGGLE_OUTPUT))
            .addAction(0, "Arrêter", action(3, ACTION_STOP))
            .build()
    }

    private fun startInForeground() {
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "GLaDOS", NotificationManager.IMPORTANCE_LOW)
        )
        ServiceCompat.startForeground(this, NOTIFICATION_ID, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
    }

    companion object {
        private const val TAG = "VoiceService"
        private const val ACTION_STOP = "fr.tsuki.glados.STOP"
        private const val ACTION_TOGGLE_TALK = "fr.tsuki.glados.TALK"
        private const val ACTION_TOGGLE_OUTPUT = "fr.tsuki.glados.OUTPUT"
        private const val CHANNEL_ID = "voice"
        private const val NOTIFICATION_ID = 1
        private const val SAMPLE_RATE = 16_000
        private const val FRAME_SAMPLES = 1024 // 64 ms
        private const val TAIL_FRAMES = 20 // ~1.3 s of silence after the talk button is released
        private const val PING_MS = 2_000L
        private const val MAX_TALK_MS = 30_000L
        private const val WAKE_LOCK_MS = 12 * 60 * 60 * 1000L // A forgotten service still lets the phone sleep
        private val TALK_KEYS = setOf(
            KeyEvent.KEYCODE_HEADSETHOOK, KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE,
            KeyEvent.KEYCODE_MEDIA_PLAY, KeyEvent.KEYCODE_MEDIA_PAUSE,
        )

        @Volatile var instance: VoiceService? = null
            private set

        fun start(context: Context) =
            ContextCompat.startForegroundService(context, Intent(context, VoiceService::class.java))

        fun stop(context: Context) = context.stopService(Intent(context, VoiceService::class.java))
    }
}
