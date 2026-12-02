"""Wire-byte counter for COSMA ledgers (VR1): counts every byte received on TLS sockets of this process (HTTP headers,
chunk framing and body as they arrive after TLS decryption, i.e. before any Content-Encoding decoding). Thread-safe."""
import ssl
import threading

_LOCK = threading.Lock()
TOTAL = [0]
_installed = [False]


def install():
    if _installed[0]:
        return
    orig_recv_into, orig_recv = ssl.SSLSocket.recv_into, ssl.SSLSocket.recv

    def recv_into(self, buffer, nbytes=0, flags=0):
        n = orig_recv_into(self, buffer, nbytes, flags)
        with _LOCK:
            TOTAL[0] += n or 0
        return n

    def recv(self, buflen=1024, flags=0):
        b = orig_recv(self, buflen, flags)
        with _LOCK:
            TOTAL[0] += len(b or b'')
        return b
    ssl.SSLSocket.recv_into, ssl.SSLSocket.recv = recv_into, recv
    _installed[0] = True


def total():
    with _LOCK:
        return TOTAL[0]
