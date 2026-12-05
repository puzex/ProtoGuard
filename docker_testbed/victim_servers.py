"""Multi-threaded Linux TCP/HTTP-Slowloris/FTP-Patator/SSH victim servers for isolated Tier-2 netns testbed."""

from __future__ import annotations

import argparse
import socket
import threading
import time


def _serve_http_slowloris_aware(host: str, port: int, stop_evt: threading.Event) -> None:
    """Raw TCP HTTP/1.1 server: sends no Bwd app payload until full headers (\\r\\n\\r\\n) arrive."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(128)
    srv.settimeout(0.25)

    def _handle_client(conn: socket.socket) -> None:
        try:
            conn.settimeout(25.0)
            buf = b""
            while not stop_evt.is_set():
                chunk = conn.recv(2048)
                if not chunk:
                    break
                buf += chunk
                if b"\r\n\r\n" in buf:
                    body = b"A" * 11400
                    resp = (
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: text/plain\r\n"
                        + f"Content-Length: {len(body)}\r\n".encode("ascii")
                        + b"Connection: close\r\n\r\n"
                        + body
                    )
                    conn.sendall(resp)
                    break
        except OSError:
            pass
        finally:
            conn.close()

    try:
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_handle_client, args=(conn,), daemon=True).start()
    finally:
        srv.close()


def _serve_ftp_patator(host: str, port: int, stop_evt: threading.Event) -> None:
    """Multi-round vsFTPd-style server on port 21 for realistic FTP-Patator flows."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(128)
    srv.settimeout(0.25)

    def _handle_client(conn: socket.socket) -> None:
        try:
            conn.settimeout(15.0)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.sendall(b"220 (vsFTPd 3.0.3)\r\n")
            buf = b""
            while not stop_evt.is_set():
                chunk = conn.recv(1024)
                if not chunk:
                    break
                buf += chunk
                while b"\r\n" in buf:
                    line, buf = buf.split(b"\r\n", 1)
                    upper = line.strip().upper()
                    if upper.startswith(b"USER "):
                        conn.sendall(b"331 Please specify the password.\r\n")
                    elif upper.startswith(b"PASS "):
                        conn.sendall(b"530 Login incorrect.\r\n")
                    elif upper.startswith(b"NOOP"):
                        conn.sendall(b"200 NOOP ok.\r\n")
                    elif upper.startswith(b"QUIT"):
                        conn.sendall(b"221 Goodbye.\r\n")
                        return
                    else:
                        conn.sendall(b"500 Unknown command.\r\n")
        except OSError:
            pass
        finally:
            conn.close()

    try:
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_handle_client, args=(conn,), daemon=True).start()
    finally:
        srv.close()


def _serve_ssh_banner(host: str, port: int, stop_evt: threading.Event) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(64)
    srv.settimeout(0.25)

    def _handle_client(conn: socket.socket) -> None:
        try:
            conn.settimeout(5.0)
            conn.sendall(b"SSH-2.0-OpenSSH_8.9p1 Ubuntu-3\r\n")
            _ = conn.recv(512)
            for _ in range(5):
                conn.sendall(b"USERAUTH_FAILURE partial=false\r\n")
                data = conn.recv(512)
                if not data:
                    break
        except OSError:
            pass
        finally:
            conn.close()

    try:
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_handle_client, args=(conn,), daemon=True).start()
    finally:
        srv.close()


def _serve_echo_port(host: str, port: int, stop_evt: threading.Event) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(64)
    srv.settimeout(0.25)
    try:
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.settimeout(2.0)
                _ = conn.recv(256)
                conn.sendall(b"OK\r\n")
            except OSError:
                pass
            finally:
                conn.close()
    finally:
        srv.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Tier-2 TCP/HTTP/FTP/SSH victim servers.")
    parser.add_argument("--host", default="10.10.0.2")
    parser.add_argument("--http-port", type=int, default=80)
    parser.add_argument("--ftp-port", type=int, default=21)
    parser.add_argument("--ssh-port", type=int, default=22)
    args = parser.parse_args()

    stop_evt = threading.Event()
    threads = [
        threading.Thread(target=_serve_http_slowloris_aware, args=(args.host, args.http_port, stop_evt), daemon=True),
        threading.Thread(target=_serve_ftp_patator, args=(args.host, args.ftp_port, stop_evt), daemon=True),
        threading.Thread(target=_serve_ssh_banner, args=(args.host, args.ssh_port, stop_evt), daemon=True),
        threading.Thread(target=_serve_echo_port, args=(args.host, 8080, stop_evt), daemon=True),
        threading.Thread(target=_serve_echo_port, args=(args.host, 443, stop_evt), daemon=True),
    ]
    for t in threads:
        t.start()

    print(f"VICTIM_READY {args.host}:{args.ftp_port},{args.ssh_port},{args.http_port},443,8080", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        stop_evt.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
