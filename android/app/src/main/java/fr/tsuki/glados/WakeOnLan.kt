package fr.tsuki.glados

import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress

/** Wakes the PC with a Wake-on-LAN magic packet (6 × 0xFF, then the MAC 16 times). */
object WakeOnLan {

    private val PORTS = intArrayOf(9, 7)

    fun parseMac(text: String): ByteArray? {
        val hex = text.trim().replace(Regex("[:\\-. ]"), "")
        if (!hex.matches(Regex("[0-9A-Fa-f]{12}"))) return null
        return ByteArray(6) { hex.substring(it * 2, it * 2 + 2).toInt(16).toByte() }
    }

    /**
     * Send the packet to the home network's broadcast addresses and, when set, to the
     * router's public address (its WoL relay or a UDP port forward). Blocking.
     * @return how many destinations received it.
     */
    fun send(settings: Settings): Int {
        val mac = parseMac(settings.wakeMac) ?: throw GladosApi.ApiException(
            "Adresse MAC du PC inconnue : ouvre l'app une fois avec le PC allumé, ou saisis-la.",
        )
        val packet = ByteArray(102).also { bytes ->
            for (i in 0 until 6) bytes[i] = 0xFF.toByte()
            for (i in 0 until 16) mac.copyInto(bytes, 6 + i * 6)
        }
        val hosts = linkedSetOf("255.255.255.255")
        settings.wakeBroadcast.takeIf { it.isNotBlank() }?.let(hosts::add)
        settings.wakeRemoteHost.takeIf { it.isNotBlank() }?.let(hosts::add)
        var sent = 0
        DatagramSocket().use { socket ->
            socket.broadcast = true
            for (host in hosts) {
                val (name, port) = splitHostPort(host)
                val address = runCatching { InetAddress.getByName(name) }.getOrNull() ?: continue
                val ports = port?.let { intArrayOf(it) } ?: PORTS
                var ok = false
                repeat(3) {
                    for (p in ports) {
                        ok = runCatching { socket.send(DatagramPacket(packet, packet.size, address, p)) }.isSuccess || ok
                    }
                }
                if (ok) sent++
            }
        }
        if (sent == 0) throw GladosApi.ApiException("Impossible d'envoyer le paquet de réveil (pas de réseau ?).")
        return sent
    }

    private fun splitHostPort(value: String): Pair<String, Int?> {
        val text = value.trim().removePrefix("udp://")
        val colon = text.lastIndexOf(':')
        if (colon > 0 && text.indexOf(':') == colon) {
            text.substring(colon + 1).toIntOrNull()?.let { return text.substring(0, colon) to it }
        }
        return text to null
    }
}
