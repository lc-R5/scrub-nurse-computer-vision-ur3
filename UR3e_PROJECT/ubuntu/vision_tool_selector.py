#!/usr/bin/env python3
"""UR3e surgical tool exchange UI. Default = local demo; --ros-preview = vision only.
Live mode requires explicit opt-in, a validated teaching setup and correlated vision.
Live stage changes use robot acknowledgements, never a UI countdown.
"""
import argparse
import json
import uuid
import time
import tkinter as tk
import unicodedata

# Single canonical ID mapping shared with both URP switches.
TOOLS = {1: "Forceps", 2: "Scissors", 3: "Hemostat"}
ALIASES = {"forceps": 1, "pinces": 1, "pinca": 1,
           "scissors": 2, "tisores": 2, "tisores_1": 2, "tisores1": 2,
           "hemostat": 3, "hemostatica": 3, "pinca_hemostatica": 3,
           **{str(i): i for i in TOOLS}}
RETURN_SECONDS = 30.0
PICK_SECONDS = 5.0
DETECT_TIMEOUT = 15.0

def tool_id(value):
    name = ''.join(c for c in unicodedata.normalize("NFKD", str(value).strip().lower())
                   if not unicodedata.combining(c))
    return ALIASES.get(name.replace(" ", "_").replace("-", "_"))

class Exchange:
    """Preview-only state machine. All timing is for visualization, not robot control."""
    def __init__(self):
        self.phase = "READY"
        self.current = None
        self.requested = None
        self.previous = None
        self.started = 0.0
        self.notice = ""
        self.detected = None

    def request(self, n, now):
        if self.phase != "READY" or n not in TOOLS:
            return False
        if n == self.current:
            self.notice = "Ja tens aquesta eina. Selecciona-ne una de diferent."
            return False
        self.previous, self.requested = self.current, n
        self.detected = None
        self.phase, self.started = "DETECT", now
        self.notice = ""
        return True

    def detection(self, n, now):
        if self.phase != "DETECT":
            return False
        if now - self.started >= DETECT_TIMEOUT:
            self.fail("Temps d’espera de visió superat.")
            return False
        if n != self.requested:
            self.notice = "La detecció no coincideix amb l’eina sol·licitada. Continuem esperant."
            return False
        self.detected = n
        self.notice = ""
        self.phase = "RETURN" if self.previous is not None else "PICK"
        self.started = now
        return True

    def fail(self, reason):
        self.phase = "READY"
        self.requested = self.previous = self.detected = None
        self.notice = reason + " No s’ha modificat l’inventari simulat."

    def tick(self, now):
        elapsed = now - self.started
        if self.phase == "DETECT" and elapsed >= DETECT_TIMEOUT:
            self.fail("Temps d’espera de visió superat.")
        elif self.phase == "RETURN" and elapsed >= RETURN_SECONDS:
            self.current = None
            self.phase, self.started = "PICK", now
        elif self.phase == "PICK" and elapsed >= PICK_SECONDS:
            self.current = self.requested
            self.phase, self.started = "READY", now
            self.notice = f"Simulació completada: {TOOLS[self.current]} lliurada."
            self.requested = self.previous = self.detected = None

    def elapsed(self, now):
        """Unbounded elapsed time for display only (monotonic clock)."""
        return max(0.0, now-self.started)

class LiveExchange(Exchange):
    """One outstanding transaction; live states never advance on estimated time."""
    def __init__(self):
        super().__init__()
        self.phase = "WAIT"
        self.status = "OFFLINE"
        self.last = None
        self.request_id = None
        self.notice = "Esperant READY del robot. Safata inicial buida."
        self.live = True

    def fault(self, reason):
        self.phase = "FAULT"
        self.notice = reason + " · Atura i revisa el sistema; no es reenvia."

    def request(self,n,now):
        if self.last is None or now-self.last >= 2 or self.status!="READY":
            return False
        if super().request(n,now):
            self.request_id=uuid.uuid4().hex
            return True
        return False

    def vision(self,data,now):
        if self.phase!="DETECT" or self.last is None or now-self.last>=2 or self.status!="READY":
            return False
        if now-self.started>=DETECT_TIMEOUT:
            self.fail("Temps d’espera de visió superat.")
            return False
        if data.get("request_id")!=self.request_id:
            return False
        if data.get("present") is not True or tool_id(data.get("tool_id"))!=self.requested:
            self.notice="Detecció no coincident o eina no present. Esperant."
            return False
        self.phase,self.started="PENDING",now
        self.notice=""
        return True

    def on_status(self,status,now):
        self.status,self.last=status,now
        if self.phase=="FAULT":
            return
        if status=="ERROR":
            self.fault("Error del robot o comunicació")
            return
        if self.phase=="WAIT":
            if status=="READY":
                self.phase="READY"
                self.notice=""
            elif status in ("BUSY","RETURN_DONE","DONE"):
                self.fault("Sessió anterior detectada en iniciar")
        elif self.phase=="READY":
            if status!="READY":
                self.fault("El robot ha deixat READY sense petició")
        elif self.phase=="DETECT":
            if status!="READY":
                self.fault("Robot no disponible durant la detecció")
        elif self.phase=="PENDING":
            if status=="BUSY":
                self.phase,self.started=("RETURN" if self.previous is not None else "PICK"),now
                self.return_confirmed=False
            elif status!="READY":
                self.fault("Resposta inesperada a la petició")
        elif self.phase in ("RETURN","PICK"):
            if status=="RETURN_DONE":
                if self.phase=="RETURN" or not self.return_confirmed:
                    self.current=None
                    self.phase,self.started="PICK",now
                    self.return_confirmed=True
                    self.notice="RETURN_DONE rebut · continuant amb la nova eina"
            elif status=="DONE":
                if self.phase!="PICK" or not self.return_confirmed:
                    self.fault("DONE sense RETURN_DONE")
                    return
                self.current=self.requested
                self.phase,self.started="DONE",now
                self.notice="DONE rebut · esperant nou READY"
            elif status=="BUSY":
                if self.phase=="PICK" and self.return_confirmed:
                    self.fault("Estat BUSY inesperat després de RETURN_DONE")
            else:
                self.fault("Intercanvi interromput")
        elif self.phase=="DONE":
            if status=="READY":
                self.phase="READY"
                self.previous=self.requested=None
                self.notice="Seqüència programada completada (DONE)."
            elif status not in ("DONE","CONNECTED","OFFLINE"):
                self.fault("Estat inesperat després de DONE")

    def fail(self,reason):
        # Before publication only. Recovery after actuation requires supervision.
        self.phase="READY" if self.status=="READY" else "WAIT"
        self.previous=self.requested=None
        self.notice=reason

    def tick(self,now):
        if self.phase=="FAULT": return
        if self.last is not None and now-self.last>=2:
            if self.phase!="WAIT":
                self.fault("S’ha perdut l’estat del robot")
            return
        if self.phase=="DETECT" and now-self.started>=DETECT_TIMEOUT:
            self.fail("Temps d’espera de visió superat.")
        elif self.phase=="PENDING" and now-self.started>=3:
            self.fault("No s’ha confirmat BUSY")
        # No timer changes RETURN/PICK to the next stage.

BG, PANEL, CARD = "#101923", "#192735", "#223547"
INK, MUTED, BLUE, GREEN, AMBER = "#f4f7fa", "#a9bdce", "#66b9ff", "#61e0b3", "#f7ba63"
BORDER = "#354a5c"

class GUI:
    def __init__(self, root, model, trigger, ros_preview=False):
        self.root, self.model, self.trigger, self.ros_preview = root, model, trigger, ros_preview
        self.hits = []
        root.title("UR3e · Instrumental quirúrgic")
        root.geometry("1160x740")
        root.minsize(830, 540)
        root.configure(bg=BG)
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<Leave>", lambda _: self.canvas.configure(cursor=""))
        for n in TOOLS:
            root.bind(str(n), lambda _, n=n: self.select(n))
        root.bind("<F11>", lambda _: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
        root.bind("<Escape>", lambda _: root.attributes("-fullscreen", False))
        self.draw()

    def select(self, n):
        if self.model.request(n, time.monotonic()):
            try:
                self.trigger(n)
            except Exception:
                self.model.fail("No s’ha pogut activar la detecció.")
        self.draw()

    def hover(self, event):
        available=any(x1 <= event.x <= x2 and y1 <= event.y <= y2
                      for x1,y1,x2,y2,n in self.hits)
        self.canvas.configure(cursor="hand2" if available else "")

    def click(self, event):
        for x1,y1,x2,y2,n in self.hits:
            if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                self.select(n)
                return

    def icon(self, n, x, y, scale, color):
        c = self.canvas
        def line(*coords, width=5):
            p = [v*scale + (x if i%2==0 else y) for i,v in enumerate(coords)]
            c.create_line(*p, fill=color, width=max(1,width*scale), capstyle="round", joinstyle="round")
        def ring(cx,cy,r):
            c.create_oval(x+(cx-r)*scale,y+(cy-r)*scale,x+(cx+r)*scale,y+(cy+r)*scale,
                          outline=color,width=max(1,4*scale))
        if n in (2,3):
            ring(-29,-14,12); ring(-29,14,12)
            line(-17,-9,0,0,43,-18 if n==2 else -11)
            line(-17,9,0,0,43,18 if n==2 else 11)
            ring(0,0,3)
            if n==3:
                line(43,-11,48,-17,width=3); line(43,11,48,17,width=3)
        elif n==1:
            line(-43,-8,-24,-10,5,-7,42,-2,49,0,width=4)
            line(-43,8,-24,10,5,7,42,2,49,0,width=4)
            line(-43,-8,-43,8,width=4)
            for k in range(-30,-8,6):
                line(k,-8,k+2,-3,width=2); line(k,8,k+2,3,width=2)

    def draw(self):
        c, m = self.canvas, self.model
        c.delete("all"); self.hits=[]
        w,h=c.winfo_width(),c.winfo_height()
        if w<10 or h<10: return
        u=min(w/1160,h/740); ox,oy=(w-1160*u)/2,(h-740*u)/2
        def p(x,y): return ox+x*u,oy+y*u
        def text(x,y,s,size=16,color=INK,bold=False,anchor="w",width=None):
            options={"width":round(width*u)} if width else {}
            c.create_text(*p(x,y),text=s,fill=color,anchor=anchor,
                          font=("DejaVu Sans",max(9,round(size*u)),"bold" if bold else "normal"),**options)
        def rect(x,y,x2,y2,fill,outline="",width=1):
            c.create_rectangle(*p(x,y),*p(x2,y2),fill=fill,outline=outline,width=max(1,width*u))
        def tool(n,x,y,scale,color=INK):
            self.icon(n,*p(x,y),scale*u,color)
        def dot(x,y,color):
            c.create_oval(*p(x-5,y-5),*p(x+5,y+5),fill=color,outline="")
        now=time.monotonic()
        live=getattr(m,"live",False)
        text(32,32,"UR3e  /  INSTRUMENTAL QUIRÚRGIC",17,BLUE,True)
        text(1128,32,"ROS 2 · LABORATORI" if live else ("ROS 2 · PREVISUALITZACIÓ" if self.ros_preview else "SIMULACIÓ LOCAL"),13,AMBER,True,"e")
        rect(32,60,1128,61,BORDER)
        # Persistent selection panel: the three tool buttons are always visible.
        # No button or hotkey can bypass model.request() or the detector.
        rect(32,82,306,670,PANEL)
        text(51,112,"SELECCIÓ D’INSTRUMENT",13,MUTED,True)
        can_select=m.phase=="READY"
        for idx,n in enumerate(TOOLS):
            y=143+135*idx
            current=n==m.current
            requested=n==m.requested and m.phase!="READY"
            enabled=can_select and not current
            if m.phase=="FAULT":
                status,color="Bloquejat · revisar",AMBER
            elif requested:
                status,color="Sol·licitada",BLUE
            elif current:
                status,color="En ús (estat lògic)",AMBER
            elif enabled:
                status,color="Selecciona",GREEN
            else:
                status,color="En espera",MUTED
            fill=CARD if enabled or requested else "#202a34"
            edge=BLUE if requested else AMBER if current else GREEN if enabled else BORDER
            rect(51,y,287,y+95,fill,edge,2 if enabled or requested or current else 1)
            rect(62,y+10,89,y+34,"#354a5c")
            text(75.5,y+22,str(n),14,INK,True,"center")
            tool(n,105,y+58,.72,INK if enabled or requested or current else MUTED)
            text(154,y+29,TOOLS[n],16,INK if enabled or requested or current else MUTED,True)
            dot(160,y+61,color)
            text(172,y+61,status,11,color)
            if enabled:
                self.hits.append((*p(51,y),*p(287,y+95),n))
        rect(51,585,287,586,BORDER)
        text(51,608,"Tecles 1–3 · o clic" if can_select else "Controls bloquejats",13,GREEN if can_select else AMBER,True)
        text(51,635,"F11 · pantalla completa",11,MUTED)
        # Main screen: camera waiting or actual stage (RETURN_DONE and DONE in live).
        rect(330,82,1128,670,PANEL)
        if m.phase=="READY":
            text(358,122,"Preparat per al canvi d’eina",29,INK,True)
            dot(364,166,GREEN)
            text(379,166,"Càmera en espera · selecciona un instrument al lateral",15,GREEN)
            rect(492,235,966,501,CARD,BORDER,2)
            text(729,270,"EINA ACTUAL DEL CIRURGIÀ",13,MUTED,True,"center")
            if m.current:
                tool(m.current,729,361,1.8,GREEN)
                text(729,452,f"{m.current}  ·  {TOOLS[m.current]}",27,INK,True,"center")
            else:
                text(729,371,"Cap eina",32,INK,True,"center")
                text(729,421,"La primera petició no necessita retorn",15,MUTED,False,"center")
            text(729,552,"Prem un dels tres botons per activar la detecció",16,BLUE,True,"center")
            text(729,625,m.notice or "En espera de la petició del cirurgià",13,MUTED,False,"center",width=720)
        elif m.phase in ("WAIT","FAULT","DONE","PENDING"):
            title={"WAIT":"Esperant robot","FAULT":"Intercanvi bloquejat","DONE":"Seqüència finalitzada","PENDING":"Petició enviada"}[m.phase]
            text(729,245,title,32,AMBER if m.phase=="FAULT" else INK,True,"center")
            text(729,320,m.notice or "Esperant confirmació BUSY",17,MUTED,False,"center",width=700)
            if live: text(729,410,"Estat robot: "+m.status,18,BLUE,True,"center")
            if m.phase=="PENDING":
                text(729,478,f"{m.elapsed(now):.1f} s",34,BLUE,True,"center")
                text(729,520,"Temps transcorregut · esperant BUSY",14,MUTED,False,"center")
        else:
            labels=[("1","Detectar"),("2","Endreçar"),("3","Agafar")]
            active={"DETECT":0,"RETURN":1,"PICK":2}[m.phase]
            for i,(num,label) in enumerate(labels):
                x=358+i*251
                skipped=i==1 and m.previous is None
                color=MUTED if skipped else GREEN if i<active else BLUE if i==active else MUTED
                text(x,118,f"{num}  {label}"+(" (omès)" if skipped else ""),14,color,True)
                rect(x,139,x+231,143,color)
            if m.phase=="DETECT":
                title,sub="Detectant l’eina sol·licitada","Model de visió activat · esperant la resposta"
                n=m.requested; color=BLUE
            elif m.phase=="RETURN":
                title,sub="Endreçant l’eina anterior","Recollida del cirurgià i retorn a la seva posició d’inventari · simulació"
                n=m.previous; color=AMBER
                if live: sub="Esperant RETURN_DONE del robot"
            else:
                title,sub="Agafant la nova eina","Recollida de l’inventari i lliurament al cirurgià · simulació"
                n=m.requested; color=GREEN
                if live: sub="Esperant DONE del robot"
            text(729,191,title,30,INK,True,"center")
            text(729,234,sub,14,MUTED,False,"center",width=720)
            rect(510,272,948,501,CARD,color,2)
            tool(n,729,361,1.8,color)
            text(729,451,f"{n}  ·  {TOOLS[n]}",27,INK,True,"center")
            # El cronòmetre compta cap amunt. No representa un percentatge real
            # ni posa fi al moviment: les fases live depenen només dels missatges.
            elapsed=m.elapsed(now)
            frac=(elapsed%1.5)/1.5
            rect(412,518,1046,527,BORDER)
            x=412+frac*514
            rect(x,518,x+120,527,color)
            text(729,560,f"{elapsed:.1f} s",35,color,True,"center")
            if m.phase=="DETECT":
                detail=f"Temps de detecció · límit d’espera {DETECT_TIMEOUT:.0f} s"
            elif live:
                detail="Temps transcorregut · esperant "+("RETURN_DONE" if m.phase=="RETURN" else "DONE")
            else:
                detail="Temps transcorregut · simulació de "+("RETURN_DONE" if m.phase=="RETURN" else "DONE")
            text(729,600,detail,15,MUTED,True,"center")
            text(729,636,m.notice or "Nova petició: "+TOOLS[m.requested]+"  ·  Anterior: "+(TOOLS[m.previous] if m.previous else "Cap"),
                 13,MUTED,False,"center",width=710)
        text(32,702,"LABORATORI: confirmació de seqüència, no verificació física." if live else "PREVISUALITZACIÓ: no envia ordres de moviment a l’UR3e.",12,AMBER,True)
        text(1128,702,"Estat  /  "+m.phase,12,MUTED,True,"e")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--demo",action="store_true",help="Simulació local (per defecte)")
    modes.add_argument("--ros-preview",action="store_true",
                       help="Activa la visió amb ROS 2; no publica ordres al robot")
    modes.add_argument("--live",action="store_true",help="Control d’intercanvi de laboratori; requereix detector correlacionat")
    parser.add_argument("--confirm-empty-start",action="store_true",help="Confirma safata buida i programa nou iniciat sota supervisió")
    args, ros_args=parser.parse_known_args()
    if args.live and not args.confirm_empty_start:
        parser.error("--live requereix --confirm-empty-start i una prova validada")
    model=LiveExchange() if args.live else Exchange()
    root=tk.Tk()
    if args.live:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import Int32,String
        rclpy.init(args=ros_args or None)
        node=Node("ur3e_vision_exchange")
        vision_pub=node.create_publisher(String,"/ur3e/vision_request_v2",1)
        tool_pub=node.create_publisher(Int32,"/ur3e/tool_request",1)
        def trigger(n):
            vision_pub.publish(String(data=json.dumps({"request_id":model.request_id,"tool_id":n})))
        def on_detection(msg):
            try: data=json.loads(msg.data)
            except (ValueError,TypeError): return
            if isinstance(data,dict) and model.vision(data,time.monotonic()):
                try: tool_pub.publish(Int32(data=model.requested))
                except Exception: model.fault("Publicació de la petició incerta")
        sub1=node.create_subscription(String,"/ur3e/tool_detection",10,on_detection)
        sub2=node.create_subscription(String,"/ur3e/status",10,lambda msg:model.on_status(msg.data,time.monotonic()))
        gui=GUI(root,model,trigger)
        def poll():
            if not rclpy.ok(): root.quit(); return
            rclpy.spin_once(node,timeout_sec=0.0)
            model.tick(time.monotonic())
            gui.draw()
            root.after(35,poll)
        root.after(35,poll)
        try: root.mainloop()
        finally:
            node.destroy_node()
            if rclpy.ok(): rclpy.shutdown()
    elif args.ros_preview:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import Int32, String
        rclpy.init(args=ros_args or None)
        node=Node("ur3e_exchange_preview")
        # Detector integration hook: subscriber must trigger inference on this event.
        # Old /ur3e/tool_name messages are accepted only in the open detection window.
        # This uncorrelated preview protocol is NOT suitable for physical actuation.
        pub=node.create_publisher(Int32,"/ur3e/vision_request",1)
        def on_name(msg):
            model.detection(tool_id(msg.data),time.monotonic())
        sub=node.create_subscription(String,"/ur3e/tool_name",1,on_name)
        def trigger(n):
            pub.publish(Int32(data=n))
        def poll():
            if not rclpy.ok():
                root.quit(); return
            rclpy.spin_once(node,timeout_sec=0.0)
            model.tick(time.monotonic())
            gui.draw()
            root.after(80,poll)
        gui=GUI(root,model,trigger,True)
        root.after(80,poll)
        try:
            root.mainloop()
        finally:
            node.destroy_node()
            if rclpy.ok(): rclpy.shutdown()
    else:
        def trigger(n):
            # Synthetic recognition after 0.9 s. No camera, no sockets, no ROS.
            root.after(900,lambda: model.detection(n,time.monotonic()))
        gui=GUI(root,model,trigger)
        def poll():
            model.tick(time.monotonic())
            gui.draw()
            root.after(80,poll)
        root.after(80,poll)
        root.mainloop()

if __name__=="__main__":
    main()
