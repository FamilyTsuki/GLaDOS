package fr.tsuki.glados

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/** State shared between the voice service and the screen. */
object AppState {

    enum class Status(val label: String) {
        STOPPED("Arrêtée"),
        CONNECTING("Connexion…"),
        LISTENING("À l'écoute"),
        TALKING("Je t'écoute…"),
        SPEAKING("Elle parle"),
    }

    data class Line(val id: Long, val fromMe: Boolean, val text: String)

    data class UiState(
        val status: Status = Status.STOPPED,
        val lines: List<Line> = emptyList(),
        val error: String? = null,
        val sending: Boolean = false,
    )

    private val _state = MutableStateFlow(UiState())
    val state = _state.asStateFlow()

    /** Whether the voice service has a live connection (her replies then arrive through it). */
    val connected: Boolean get() = _state.value.status !in setOf(Status.STOPPED, Status.CONNECTING)

    fun setStatus(status: Status) = _state.update { it.copy(status = status) }

    fun setError(message: String?) = _state.update { it.copy(error = message) }

    fun setSending(sending: Boolean) = _state.update { it.copy(sending = sending) }

    fun add(fromMe: Boolean, text: String) {
        if (text.isBlank()) return
        _state.update { state ->
            val last = state.lines.firstOrNull()
            // One reply is spoken sentence by sentence; show it as one bubble.
            val lines = if (!fromMe && last != null && !last.fromMe && System.nanoTime() - last.id < MERGE_NS) {
                listOf(last.copy(id = System.nanoTime(), text = last.text + " " + text.trim())) + state.lines.drop(1)
            } else {
                listOf(Line(System.nanoTime(), fromMe, text.trim())) + state.lines
            }
            state.copy(lines = lines.take(MAX_LINES))
        }
    }

    private const val MAX_LINES = 100
    private const val MERGE_NS = 8_000_000_000L
}
