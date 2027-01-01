"""HTTP/HTTPS proxy on a Unix socket. Runs OUTSIDE the sandbox, one per session.

The sandbox has no network interface except loopback. This socket is its only way out, for ports 80
and 443. With "*" in the allow file every public host is reachable. Addresses inside the cluster
(private ranges, loopback) are always refused, so a session cannot reach services of other jobs or
of other sessions. Host names and times are logged, no paths and no content.
"""
import argparse
import asyncio
import ipaddress
import os
import socket
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

LIMIT = 65536
PORTS = {80, 443}

def load(path):
    with open(path, encoding="utf8") as f:
        rows = (line.split("#", 1)[0].strip().lower() for line in f)
        return {row for row in rows if row}

def parse(words, headers):
    """Host, port and, for plain http, the request to forward. A CONNECT tunnel has no such request."""
    if len(words) != 3:
        raise ValueError("not a proxy request")
    if words[0] == "CONNECT":
        host, _, port = words[1].rpartition(":")
        return host.lower(), int(port), None
    url = urlsplit(words[1])
    if url.scheme.lower() != "http" or not url.hostname:
        raise ValueError("not a proxy request")
    drop = (b"proxy-", b"connection:", b"keep-alive:")
    keep = [h for h in headers.split(b"\r\n") if h and not h.lower().startswith(drop)]
    path = urlunsplit(("", "", url.path or "/", url.query, ""))
    first = [f"{words[0]} {path} HTTP/1.1".encode("latin1"), *keep, b"Connection: close", b"", b""]
    return url.hostname.lower(), url.port or 80, b"\r\n".join(first)

async def public_addresses(host, port):
    """Addresses of a host, or nothing if any of them is not a public one."""
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, family=socket.AF_INET, type=socket.SOCK_STREAM)
    found = list(dict.fromkeys(info[4][0] for info in infos))
    return found if all(ipaddress.ip_address(a).is_global for a in found) else []

async def pump(reader, writer):
    try:
        while data := await reader.read(LIMIT):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except (ConnectionError, OSError):
        writer.close()

class Proxy:
    def __init__(self, allow, log):
        self.allow, self.log = allow, open(log, "a", buffering=1, encoding="utf8")

    def note(self, verdict, target):
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.log.write(f"{now}\t{verdict}\t{target[:200]!r}\n")

    async def refuse(self, writer, verdict, target, status):
        self.note(verdict, target)
        writer.write(f"HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode())
        await writer.drain()

    async def handle(self, reader, writer):
        up = None
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 60)
            line, _, headers = head.partition(b"\r\n")
            words = line.decode("latin1").split()
            try:
                host, port, first = parse(words, headers)
            except ValueError:
                return await self.refuse(writer, "BAD", " ".join(words[:2]), "400 Bad Request")
            target = f"{host}:{port}"
            if port not in PORTS or not ("*" in self.allow or host in self.allow):
                return await self.refuse(writer, "DENY", target, "403 Forbidden")
            try:
                addresses = await asyncio.wait_for(public_addresses(host, port), 20)
            except (OSError, UnicodeError, asyncio.TimeoutError):
                return await self.refuse(writer, "FAIL", target, "502 Bad Gateway")
            if not addresses:
                return await self.refuse(writer, "DENY-INTERNAL", target, "403 Forbidden")
            for address in addresses:
                try:
                    up_reader, up = await asyncio.wait_for(asyncio.open_connection(address, port), 15)
                    break
                except (OSError, asyncio.TimeoutError):
                    continue
            if up is None:
                return await self.refuse(writer, "FAIL", target, "502 Bad Gateway")
            self.note("ALLOW", target)
            if first is None:
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                await writer.drain()
            else:
                up.write(first)
                await up.drain()
            await asyncio.gather(pump(reader, up), pump(up_reader, writer))
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError):
            pass
        finally:
            for w in (writer, up):
                if w is not None:
                    w.close()

async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", required=True)
    p.add_argument("--allow", required=True)
    p.add_argument("--log", required=True)
    a = p.parse_args()
    os.umask(0o177)
    proxy = Proxy(load(a.allow), a.log)
    server = await asyncio.start_unix_server(proxy.handle, a.socket, limit=LIMIT)
    proxy.note("START", ",".join(sorted(proxy.allow)))
    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())
