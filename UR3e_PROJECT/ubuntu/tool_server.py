"""One robot, one request at a time; no queue, no automatic resend."""
import socket

class ToolServer:
    def __init__(self, host, port, robot_ip):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind((host, port))
        self.listener.listen(2)
        self.listener.setblocking(False)
        self.robot_ip = robot_ip
        self.conn = None
        self.buf = b''
        self.events = []
        self._state = 'OFFLINE'
        self.tool = 0
        self.fault = False

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, value):
        if value != self._state:
            self._state = value
            self.events.append(value)

    def drain_events(self):
        events, self.events = self.events, []
        return events

    def disconnect(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        self.buf = b''
        if self.state in ('BUSY', 'RETURN_DONE'):
            self.fault = True
            self.state = 'ERROR'
        elif self.state not in ('DONE', 'ERROR'):
            self.state = 'OFFLINE'

    def fail(self):
        self.fault = True
        self.state = 'ERROR'
        self.disconnect()

    def poll(self):
        try:
            conn, addr = self.listener.accept()
            if self.conn is not None or self.fault or addr[0] != self.robot_ip:
                conn.close()
            else:
                self.conn = conn
                self.conn.setblocking(False)
                self.buf = b''
                self.tool = 0
                self.state = 'CONNECTED'
        except BlockingIOError:
            pass
        if self.conn is None:
            return
        try:
            chunk = self.conn.recv(4096)
        except BlockingIOError:
            return
        except OSError:
            self.disconnect()
            return
        if not chunk:
            self.disconnect()
            return
        self.buf += chunk
        if len(self.buf) > 1024:
            self.fail()
            return
        while b'\n' in self.buf:
            line, self.buf = self.buf.split(b'\n', 1)
            line = line.rstrip(b'\r')
            if line == b'READY' and self.state == 'CONNECTED':
                self.state = 'READY'
            elif line == b'RETURN_DONE' and self.state == 'BUSY':
                self.state = 'RETURN_DONE'
            elif line == b'DONE' and self.state == 'RETURN_DONE':
                self.state = 'DONE'
            else:
                self.fail()
                return

    def request(self, tool):
        if tool not in (1, 2, 3):
            return False, 'Invalid tool (1-3 only)'
        if self.state != 'READY' or self.conn is None:
            return False, 'Robot not READY; request discarded'
        self.tool = tool
        self.state = 'BUSY'  # even if send fails, outcome could be uncertain
        try:
            self.conn.settimeout(0.2)
            self.conn.sendall(f'({tool})\n'.encode('ascii'))
            self.conn.setblocking(False)
        except OSError:
            self.fail()
            return False, 'Send failed; supervised recovery required'
        return True, f'Tool {tool} sent'

    def close(self):
        self.disconnect()
        self.listener.close()
