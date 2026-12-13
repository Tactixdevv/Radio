"""Servidor relay de la radio (WebSocket).

Corre en cualquier lado: tu PC, un VPS, Render, Railway, Oracle...
Lee el puerto de la variable PORT (la ponen los hostings) o --port.

- Agrupa clientes por canal.
- Half-duplex: solo 1 habla por canal; si otro aprieta PTT recibe BUSY.
- Responde "OK" a peticiones HTTP normales (health check del hosting).

Uso local:  python server.py --port 5005
"""
import argparse
import asyncio
import json
import os
from http import HTTPStatus

from websockets.asyncio.server import broadcast, serve

from protocol import AUDIO, BUSY, INFO, JOIN, PING, TX_END, TX_START, pack, unpack

MAX_WRITE_BUFFER = 256 * 1024  # cliente lento -> se le tira audio en vez de llenarle la RAM al server


class Client:
    def __init__(self, ws):
        self.ws = ws
        self.name = "?"
        self.channel = None


channels: dict[str, set] = {}
talkers: dict[str, Client] = {}


def _fast(c):
    t = c.ws.transport
    return t is not None and t.get_write_buffer_size() < MAX_WRITE_BUFFER


def send(c, data):
    broadcast([c.ws], data)  # no bloquea


def bcast(ch, data, exclude=None, droppable=False):
    targets = [c.ws for c in channels.get(ch, ()) if c is not exclude and (not droppable or _fast(c))]
    if targets:
        broadcast(targets, data)


def send_info(ch):
    members = channels.get(ch, set())
    payload = json.dumps({"users": len(members), "names": sorted(m.name for m in members)}).encode()
    bcast(ch, pack(INFO, payload))


def leave(c):
    ch = c.channel
    if ch is None:
        return
    if talkers.get(ch) is c:
        del talkers[ch]
        bcast(ch, pack(TX_END, c.name.encode()), exclude=c)
    members = channels.get(ch)
    if members:
        members.discard(c)
        if not members:
            del channels[ch]
    c.channel = None
    send_info(ch)


async def handle(ws):
    c = Client(ws)
    addr = ws.remote_address
    print(f"[+] {addr}", flush=True)
    try:
        async for raw in ws:
            if isinstance(raw, str):
                continue
            try:
                t, data = unpack(raw)
            except ValueError:
                continue
            ch = c.channel

            if t == JOIN:
                info = json.loads(data)
                leave(c)
                c.name = str(info.get("name", "?"))[:24] or "?"
                c.channel = str(info.get("channel", "1"))[:16]
                channels.setdefault(c.channel, set()).add(c)
                print(f"    {c.name} -> canal {c.channel}", flush=True)
                send_info(c.channel)
                cur = talkers.get(c.channel)
                if cur:
                    send(c, pack(TX_START, cur.name.encode()))

            elif t == PING or ch is None:
                continue

            elif t == TX_START:
                cur = talkers.get(ch)
                if cur is not None and cur is not c:
                    send(c, pack(BUSY, cur.name.encode()))
                else:
                    talkers[ch] = c
                    bcast(ch, pack(TX_START, c.name.encode()), exclude=c)

            elif t == AUDIO:
                if talkers.get(ch) is c:
                    bcast(ch, pack(AUDIO, data), exclude=c, droppable=True)

            elif t == TX_END:
                if talkers.get(ch) is c:
                    del talkers[ch]
                    bcast(ch, pack(TX_END, c.name.encode()), exclude=c)
    except (json.JSONDecodeError, ConnectionError):
        pass
    finally:
        leave(c)
        print(f"[-] {addr} ({c.name})", flush=True)


def health(connection, request):
    # GET normal (navegador / health check) -> 200 OK. Upgrade a WebSocket -> sigue normal.
    if request.headers.get("Upgrade", "").lower() != "websocket":
        return connection.respond(HTTPStatus.OK, "Radio server OK\n")
    return None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5005)))
    args = ap.parse_args()
    async with serve(handle, args.host, args.port, process_request=health,
                     max_size=2**16, ping_interval=20, ping_timeout=20) as server:
        print(f"Servidor de radio en ws://{args.host}:{args.port}", flush=True)
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
