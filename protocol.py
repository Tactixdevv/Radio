"""Protocolo compartido cliente/servidor.

Cada mensaje WebSocket binario = [tipo: 1 byte][payload]
"""

JOIN = 1      # cliente -> server : json {"name", "channel"}
TX_START = 2  # cliente -> server : (vacío)   | server -> cliente : nombre de quien habla
AUDIO = 3     # PCM int16 mono 16 kHz, 320 samples (20 ms)
TX_END = 4    # cliente -> server : (vacío)   | server -> cliente : nombre
BUSY = 5      # server -> cliente : canal ocupado, payload = nombre de quien habla
INFO = 6      # server -> cliente : json {"users": n, "names": [...]}
PING = 7      # cliente -> server : keepalive (que el hosting no lo duerma)


def pack(msg_type: int, payload: bytes = b"") -> bytes:
    return bytes([msg_type]) + payload


def unpack(msg: bytes):
    if not msg:
        raise ValueError("mensaje vacío")
    return msg[0], bytes(msg[1:])
