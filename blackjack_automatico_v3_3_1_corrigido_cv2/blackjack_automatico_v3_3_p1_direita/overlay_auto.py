"""Leitor automático calibrável para a mesa inferior da transmissão."""
from __future__ import annotations

import ctypes, json, os, sys, threading, time, tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

try:
    import cv2, mss, numpy as np
    from PIL import Image, ImageTk
except ImportError as exc:
    root=tk.Tk(); root.withdraw()
    messagebox.showerror("Dependências ausentes", "Execute INSTALAR_LEITOR.bat.\n\n"+str(exc))
    raise SystemExit(1)

from blackjack_core import Card, Hand, recommend_action
from live_state import ZoneState
from vision_core import HI_LO, detect_cards
from rank_recognizer import BuiltinRankRecognizer
from counting_systems import summary
from seat_detector import active_seats, group_detections

VERSION="3.3"
ZONES=("CR","P1","P2","P3","P4","P5","P6","P7")
COLORS={"CR":"#ffd34e", **{f"P{i}":"#4da3ff" for i in range(1,8)}}
BG,PANEL,TEXT,MUTED,GREEN="#07111f","#0e1d2f","#f4f7fb","#9fb0c3","#48d582"

def data_dir():
    base=Path(os.environ.get("LOCALAPPDATA",Path.home())) if sys.platform=="win32" else Path.home()/".blackjack_mascara"
    p=base/"BlackjackAutoReconhecimento30"; p.mkdir(parents=True,exist_ok=True); return p

def exclude_capture(window):
    if sys.platform!="win32": return
    try:
        hwnd=ctypes.windll.user32.GetParent(window.winfo_id())
        ctypes.windll.user32.SetWindowDisplayAffinity(hwnd,0x11)
    except Exception: pass

class RegionSelector(tk.Toplevel):
    """Tela azul temporária usada somente para escolher a mesa inteira."""
    def __init__(self,parent,callback):
        super().__init__(parent); self.parent,self.callback=parent,callback; self.start=self.rect=None
        self.overrideredirect(True); self.attributes("-topmost",True); self.attributes("-alpha",.32)
        w,h=self.winfo_screenwidth(),self.winfo_screenheight(); self.geometry(f"{w}x{h}+0+0")
        self.canvas=tk.Canvas(self,bg="#0b66ff",cursor="cross",highlightthickness=0); self.canvas.pack(fill="both",expand=True)
        self.canvas.create_text(w//2,45,text="ARRASTE AO REDOR DE TODA A MESA DE BAIXO • ESC cancela",fill="white",font=("Segoe UI Semibold",15))
        self.bind("<Escape>",self.cancel); self.canvas.bind("<ButtonPress-1>",self.down); self.canvas.bind("<B1-Motion>",self.move); self.canvas.bind("<ButtonRelease-1>",self.up); self.grab_set()
    def cancel(self,_=None): self.destroy(); self.parent.deiconify(); self.parent.lift()
    def down(self,e):
        self.start=(e.x_root,e.y_root)
        if self.rect:self.canvas.delete(self.rect)
        self.rect=self.canvas.create_rectangle(e.x,e.y,e.x,e.y,outline="white",width=3)
    def move(self,e):
        if self.start and self.rect:self.canvas.coords(self.rect,self.start[0],self.start[1],e.x_root,e.y_root)
    def up(self,e):
        if not self.start:return
        x1,y1=self.start; x2,y2=e.x_root,e.y_root; region={"left":min(x1,x2),"top":min(y1,y2),"width":abs(x2-x1),"height":abs(y2-y1)}; self.destroy()
        if region["width"]>=300 and region["height"]>=180:self.callback(region)
        else:self.parent.deiconify(); self.parent.lift()

class App(tk.Tk):
    def __init__(self):
        super().__init__(); self.title(f"Blackjack Auto Mesa v{VERSION}"); self.geometry("540x500+10+60"); self.resizable(False,False); self.configure(bg=BG); self.attributes("-topmost",True)
        self.recognizer=BuiltinRankRecognizer(); self.layout=data_dir()/"area_v33.json"; self.region=self.load_region()
        self.states={z:ZoneState() for z in ZONES}; self.history=[]; self.running_count=0
        self.running=self.busy=False; self.result=self.error=None; self.last=[]; self.frames=0
        self.status=tk.StringVar(value="Selecione uma vez a mesa inteira de baixo."); self.count=tk.StringVar(); self.hands=tk.StringVar(); self.models=tk.StringVar()
        self.selected=None; self.active=set(); self.scores={}; self._build(); self._render(); exclude_capture(self); self.protocol("WM_DELETE_WINDOW",self.close)
    def _build(self):
        style=ttk.Style(self); style.theme_use("clam"); style.configure("TFrame",background=BG); style.configure("TLabel",background=BG,foreground=TEXT); style.configure("TButton",font=("Segoe UI Semibold",8),padding=3)
        root=ttk.Frame(self,padding=6); root.pack(fill="both",expand=True)
        ttk.Label(root,text=f"LEITOR AUTOMÁTICO DA MESA v{VERSION}",font=("Segoe UI Semibold",12)).pack(anchor="w")
        ttk.Label(root,textvariable=self.status,foreground=MUTED,font=("Segoe UI",8),wraplength=525).pack(anchor="w")
        bar=ttk.Frame(root); bar.pack(fill="x",pady=4)
        ttk.Button(bar,text="SELECIONAR MESA",command=self.select_region).pack(side="left")
        self.live=ttk.Button(bar,text="INICIAR AO VIVO",command=self.toggle); self.live.pack(side="left",padx=3)
        ttk.Button(bar,text="LIMPAR RODADA",command=self.clear_round).pack(side="left"); ttk.Button(bar,text="NOVO SHOE",command=self.new_shoe).pack(side="right")
        info=ttk.Frame(root); info.pack(fill="x")
        ttk.Label(info,textvariable=self.count,font=("Consolas",9),justify="left").pack(side="left",anchor="n",expand=True,fill="x")
        ttk.Label(info,textvariable=self.hands,font=("Consolas",9),justify="left").pack(side="left",anchor="n",expand=True,fill="x")
        ttk.Separator(root).pack(fill="x",pady=3); ttk.Label(root,textvariable=self.models,font=("Segoe UI",8)).pack(anchor="w")
        self.list=tk.Listbox(root,height=7,bg=PANEL,fg=TEXT,selectbackground="#4da3ff",font=("Consolas",8),borderwidth=0); self.list.pack(fill="both",expand=True)
    def load_region(self):
        try:return json.loads(self.layout.read_text(encoding="utf-8"))
        except Exception:return None
    def select_region(self):
        was_running=self.running; self.running=False; self.withdraw()
        self.after(180,lambda:RegionSelector(self,lambda r:self.region_selected(r,was_running)))
    def region_selected(self,region,resume=False):
        self.region=region; self.layout.write_text(json.dumps(region,indent=2),encoding="utf-8"); self.deiconify(); self.lift()
        self.status.set(f"Mesa selecionada: {region['width']} × {region['height']} — nenhuma caixa ficará sobre o vídeo.")
        if resume:self.running=True; self.live.configure(text="PARAR"); self.after(40,self.tick)
    def toggle(self):
        if not self.region: messagebox.showinfo("Selecionar mesa","Primeiro clique em SELECIONAR MESA e marque toda a mesa de baixo."); return
        self.running=not self.running; self.live.configure(text="PARAR" if self.running else "INICIAR AO VIVO")
        if self.running: self.after(40,self.tick)
    def tick(self):
        if not self.running:return
        if self.result is not None: r=self.result; self.result=None; self.apply_result(r)
        if self.error is not None: self.status.set("Falha: "+self.error); self.error=None
        if not self.busy:
            self.busy=True; threading.Thread(target=self.worker,args=(dict(self.region),),daemon=True).start()
        self.after(90,self.tick)
    def worker(self,rect):
        try:
            with mss.mss() as sct:
                frame=np.array(sct.grab(rect))[:,:,:3]; detections=self.recognizer.classify_all(detect_cards(frame))
            active,scores=active_seats(frame)
            grouped=group_detections(detections,frame.shape,active)
            result=([(z,grouped[z],frame) for z in ZONES],active,scores)
            self.result=result
        except Exception as exc:self.error=str(exc)
        finally:self.busy=False
    def apply_result(self,payload):
        result,self.active,self.scores=payload
        self.last=[]; known_total=0
        for z,dets,frame in result:
            known=sorted((d for d in dets if d.label!="?"),key=lambda d:d.center[0]); ranks=[d.label for d in known]; known_total+=len(known)
            for rank in self.states[z].update(ranks): self.history.append((z,rank)); self.running_count+=HI_LO[rank]
            self.last.extend((z,d,frame) for d in dets)
        self.frames+=1; self.list.delete(0,"end")
        for z,d,_ in self.last[:30]:self.list.insert("end",f"{z:>2}  {d.label:>2}  {d.confidence*100:3.0f}%")
        self.status.set(f"● AO VIVO — quadro {self.frames} • ativos {len(self.active)} • candidatos {len(self.last)} • reconhecidos {known_total}"); self._render()
    def _render(self):
        ranks=[rank for _,rank in self.history]; s=summary(ranks); c=s["counts"]
        self.count.set(f"CONTAGENS — 8 BARALHOS\nVistas: {len(ranks)}/416  Rest.: {s['remaining']}\nHi-Lo {c['Hi-Lo']:+g}  Verd. {s['true']:+.2f}\nKO {c['KO']:+g}  Hi-Opt {c['Hi-Opt II']:+g}\nOmega {c['Omega II']:+g}  Wong {c['Wong Halves']:+g}\nBaixa {s['p_low']:.1f}% | Alta {s['p_high']:.1f}%")
        dealer=self.states["CR"].visible; up=Card(dealer[0],"♠") if dealer else None; lines=[]
        for z in ZONES:
            ranks=self.states[z].visible; suffix=""
            if z!="CR" and up and len(ranks)>=2:
                hand=Hand([Card(r,"♠") for r in ranks],0,0); action,_=recommend_action(hand,up); suffix=f" = {hand.total} → {action}"
            marker="●" if z=="CR" or z in self.active else "○"
            lines.append(f"{marker}{z:>2}: {'+'.join(ranks) if ranks else '—'}{suffix}")
        self.hands.set("MÃOS (● ativo)\n"+"\n".join(lines)); self.models.set("MAPA FIXO: P1 DIREITA → P7 ESQUERDA — leituras duvidosas são recusadas")
    def clear_round(self): self.states={z:ZoneState() for z in ZONES}; self._render()
    def new_shoe(self):
        if messagebox.askyesno("Novo shoe","Zerar toda a contagem?"):self.history=[]; self.running_count=0; self.clear_round()
    def close(self):
        self.running=False; self.destroy()
