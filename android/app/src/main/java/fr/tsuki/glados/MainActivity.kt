package fr.tsuki.glados

import android.Manifest
import android.content.Intent
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private val Amber = Color(0xFFFFB000)

private val Colors: ColorScheme = darkColorScheme(
    primary = Amber,
    onPrimary = Color(0xFF1C1C1E),
    background = Color(0xFF121214),
    surface = Color(0xFF121214),
    surfaceVariant = Color(0xFF26262A),
)

class MainActivity : ComponentActivity() {

    private lateinit var settings: Settings
    private lateinit var api: GladosApi
    private var shared by mutableStateOf("")

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        settings = Settings(this)
        api = GladosApi(settings)
        val wanted = mutableListOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.BLUETOOTH_CONNECT)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) wanted += Manifest.permission.POST_NOTIFICATIONS
        permissions.launch(wanted.toTypedArray())
        readShare(intent)
        setContent {
            MaterialTheme(colorScheme = Colors) {
                Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                    var paired by remember { mutableStateOf(settings.paired) }
                    if (paired) {
                        Home(onUnpair = { VoiceService.stop(this); settings.unpair(); paired = false })
                    } else {
                        Pair(onPaired = { paired = true; VoiceService.start(this) })
                    }
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        readShare(intent)
    }

    private fun readShare(intent: Intent?) {
        if (intent?.action == Intent.ACTION_SEND) shared = intent.getStringExtra(Intent.EXTRA_TEXT).orEmpty()
    }

    @Composable
    private fun Pair(onPaired: () -> Unit) {
        var link by remember { mutableStateOf("") }
        var clientId by remember { mutableStateOf(settings.accessClientId) }
        var secret by remember { mutableStateOf(settings.accessClientSecret) }
        var error by remember { mutableStateOf<String?>(null) }
        var busy by remember { mutableStateOf(false) }
        val scope = rememberCoroutineScope()
        Column(
            Modifier.fillMaxSize().safeDrawingPadding().imePadding().padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text("Connecter GLaDOS", style = MaterialTheme.typography.headlineMedium)
            Text(
                "Sur le PC : glados pair, puis colle ici le lien qui commence par https://ton-domaine/?token=…",
                style = MaterialTheme.typography.bodyMedium,
            )
            OutlinedTextField(link, { link = it }, Modifier.fillMaxWidth(), label = { Text("Lien d'appairage") }, singleLine = true)
            Text("Jeton de service Cloudflare Access (si activé)", style = MaterialTheme.typography.labelLarge)
            OutlinedTextField(clientId, { clientId = it }, Modifier.fillMaxWidth(), label = { Text("Client ID") }, singleLine = true)
            OutlinedTextField(
                secret, { secret = it }, Modifier.fillMaxWidth(), label = { Text("Client Secret") }, singleLine = true,
                visualTransformation = PasswordVisualTransformation(),
            )
            error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            Button(
                enabled = !busy && link.isNotBlank(),
                onClick = {
                    busy = true
                    error = null
                    settings.accessClientId = clientId
                    settings.accessClientSecret = secret
                    scope.launch {
                        val result = withContext(Dispatchers.IO) { runCatching { api.pair(link) } }
                        busy = false
                        result.onSuccess {
                            Thread { runCatching { api.learnWakeTarget() } }.start()
                            onPaired()
                        }.onFailure { error = GladosApi.describe(it) }
                    }
                },
            ) { Text(if (busy) "Connexion…" else "Appairer") }
        }
    }

    @Composable
    private fun Home(onUnpair: () -> Unit) {
        val state by AppState.state.collectAsStateWithLifecycle()
        var mic by remember { mutableStateOf(settings.mic) }
        var output by remember { mutableStateOf(settings.output) }
        var earbuds by remember { mutableStateOf(settings.earbudMic) }
        var draft by remember { mutableStateOf("") }
        var wakeNote by remember { mutableStateOf<String?>(null) }
        var wakeSettings by remember { mutableStateOf(false) }
        val scope = rememberCoroutineScope()
        val running = state.status != AppState.Status.STOPPED
        if (shared.isNotBlank()) { draft = shared; shared = "" }

        fun wake() {
            wakeNote = "Réveil du PC…"
            scope.launch {
                val result = withContext(Dispatchers.IO) { runCatching { WakeOnLan.send(settings) } }
                result.onSuccess {
                    wakeNote = "Paquet de réveil envoyé : GLaDOS revient dans une minute environ."
                    // Turn the voice link on: it keeps retrying until the PC answers.
                    if (!running) VoiceService.start(this@MainActivity)
                }.onFailure { wakeNote = GladosApi.describe(it) }
            }
        }

        if (wakeSettings) WakeSettings(onDismiss = { wakeSettings = false })

        fun send() {
            val text = draft.trim()
            if (text.isEmpty()) return
            draft = ""
            AppState.add(fromMe = true, text = text)
            AppState.setSending(true)
            scope.launch {
                val result = withContext(Dispatchers.IO) { runCatching { api.chat(text) } }
                AppState.setSending(false)
                result.onSuccess { reply ->
                    // Connected: the reply already arrived (and was spoken) through the voice link.
                    if (!AppState.connected) AppState.add(fromMe = false, text = reply)
                }.onFailure { AppState.setError(GladosApi.describe(it)) }
            }
        }

        Column(Modifier.fillMaxSize().safeDrawingPadding().imePadding().padding(horizontal = 16.dp)) {
            Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("GLaDOS", style = MaterialTheme.typography.titleLarge)
                    Text(state.status.label, color = MaterialTheme.colorScheme.primary)
                }
                Switch(running, { on -> if (on) VoiceService.start(this@MainActivity) else VoiceService.stop(this@MainActivity) })
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Settings.Mic.entries.forEach { value ->
                    FilterChip(mic == value, {
                        mic = value
                        VoiceService.instance?.setMic(value) ?: run { settings.mic = value }
                    }, label = { Text(value.label) })
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                Settings.Output.entries.forEach { value ->
                    FilterChip(output == value, {
                        output = value
                        VoiceService.instance?.setOutput(value) ?: run { settings.output = value }
                    }, label = { Text(value.label) })
                }
                Spacer(Modifier.weight(1f))
                Text("Micro écouteurs", style = MaterialTheme.typography.labelMedium)
                Switch(earbuds, { earbuds = it; settings.earbudMic = it }, Modifier.padding(start = 4.dp))
            }
            state.error?.let {
                Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(vertical = 4.dp))
            }
            LazyColumn(Modifier.weight(1f).fillMaxWidth(), reverseLayout = true, verticalArrangement = Arrangement.spacedBy(6.dp)) {
                items(state.lines, key = { it.id }) { line -> Bubble(line) }
            }
            if (running) TalkButton(state.status == AppState.Status.TALKING)
            Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    draft, { draft = it }, Modifier.weight(1f), placeholder = { Text("Écrire à GLaDOS") },
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                    keyboardActions = KeyboardActions(onSend = { send() }),
                    maxLines = 4,
                )
                TextButton(::send, enabled = !state.sending && draft.isNotBlank()) { Text(if (state.sending) "…" else "Envoyer") }
            }
            wakeNote?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                TextButton(::wake) { Text("Réveiller le PC") }
                TextButton({ wakeSettings = true }) { Text("Réglages réveil") }
                Spacer(Modifier.weight(1f))
                TextButton(onUnpair) { Text("Désappairer") }
            }
        }
    }

    @Composable
    private fun WakeSettings(onDismiss: () -> Unit) {
        var mac by remember { mutableStateOf(settings.wakeMac) }
        var remote by remember { mutableStateOf(settings.wakeRemoteHost) }
        val valid = mac.isBlank() || WakeOnLan.parseMac(mac) != null
        AlertDialog(
            onDismissRequest = onDismiss,
            title = { Text("Réveil du PC") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        "La MAC est apprise toute seule quand le PC est allumé. À la maison (Wi-Fi), rien d'autre à faire. " +
                            "Depuis l'extérieur : l'adresse publique de la box (ou son nom DynDNS) avec un relais Wake-on-LAN activé.",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    OutlinedTextField(
                        mac, { mac = it }, Modifier.fillMaxWidth(), label = { Text("Adresse MAC du PC") },
                        singleLine = true, isError = !valid,
                    )
                    OutlinedTextField(
                        remote, { remote = it }, Modifier.fillMaxWidth(),
                        label = { Text("Adresse externe (optionnel, hôte:port)") }, singleLine = true,
                    )
                }
            },
            confirmButton = {
                TextButton(
                    enabled = valid,
                    onClick = { settings.wakeMac = mac; settings.wakeRemoteHost = remote; onDismiss() },
                ) { Text("Enregistrer") }
            },
            dismissButton = { TextButton(onDismiss) { Text("Annuler") } },
        )
    }

    @Composable
    private fun TalkButton(talking: Boolean) {
        Box(Modifier.fillMaxWidth().padding(top = 8.dp), contentAlignment = Alignment.Center) {
            Box(
                Modifier.size(120.dp).clip(CircleShape)
                    .background(if (talking) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surfaceVariant)
                    .pointerInput(Unit) {
                        detectTapGestures(onPress = {
                            VoiceService.instance?.setTalking(true)
                            tryAwaitRelease()
                            VoiceService.instance?.setTalking(false)
                        })
                    },
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    if (talking) "Je t'écoute" else "Maintenir\npour parler",
                    color = if (talking) MaterialTheme.colorScheme.onPrimary else Color.White,
                    style = MaterialTheme.typography.labelLarge,
                )
            }
        }
        Spacer(Modifier.height(4.dp))
    }

    @Composable
    private fun Bubble(line: AppState.Line) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = if (line.fromMe) Arrangement.End else Arrangement.Start) {
            Text(
                line.text,
                Modifier.widthIn(max = 300.dp).clip(RoundedCornerShape(14.dp))
                    .background(if (line.fromMe) Color(0xFF3A3A3C) else Color(0xFF2B2416))
                    .padding(horizontal = 12.dp, vertical = 8.dp),
                color = if (line.fromMe) Color.White else Color(0xFFFFE2A8),
            )
        }
    }
}
