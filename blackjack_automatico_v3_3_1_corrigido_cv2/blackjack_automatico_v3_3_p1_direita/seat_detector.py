"""Detecção dos assentos ocupados e agrupamento de cartas."""
import cv2
import numpy as np

# Coordenadas medidas no recorte real da mesa Blaze em 1366x768.  O plano 3-D
# comprime o arco: as cartas não ficam nas extremidades 12%/88% usadas antes.
ANCHORS={"P1":(.735,.48),"P2":(.675,.58),"P3":(.595,.68),"P4":(.500,.72),"P5":(.415,.68),"P6":(.345,.58),"P7":(.285,.48)}
CARD_ANCHORS={"CR":(.500,.105),"P1":(.705,.375),"P2":(.615,.555),"P3":(.505,.645),"P4":(.405,.650),"P5":(.330,.565),"P6":(.270,.455),"P7":(.205,.335)}

def chip_scores(frame):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV); h,w=frame.shape[:2]; out={}; radius=max(10,int(min(w,h)*.035))
    for seat,(nx,ny) in ANCHORS.items():
        cx,cy=int(nx*w),int(ny*h); roi=hsv[max(0,cy-radius):cy+radius,max(0,cx-radius):cx+radius]
        if roi.size==0: out[seat]=0.; continue
        sat,val=roi[:,:,1],roi[:,:,2]
        out[seat]=float(.55*np.mean((sat>55)&(val>55))+.25*np.mean(val>185)+.20*np.std(val)/128)
    return out

def active_seats(frame):
    scores=chip_scores(frame); values=np.array(list(scores.values()),dtype=float)
    threshold=max(.115,float(np.median(values)+.025))
    return {seat for seat,score in scores.items() if score>=threshold},scores

def group_detections(detections, frame_shape, active=None):
    # Nao limita pelas fichas: uma ficha nao detectada deslocava P1 para P2.
    h,w=frame_shape[:2]; allowed=set(CARD_ANCHORS); grouped={z:[] for z in CARD_ANCHORS}
    for d in detections:
        x,y=d.center; nx,ny=x/max(w,1),y/max(h,1)
        zone=min(allowed,key=lambda z:(nx-CARD_ANCHORS[z][0])**2+1.45*(ny-CARD_ANCHORS[z][1])**2)
        # Uma zona estreita impede textos, fichas e símbolos centrais de serem
        # atribuídos a uma mão.  A tolerância horizontal é maior para hit/split.
        dx=abs(nx-CARD_ANCHORS[zone][0]); dy=abs(ny-CARD_ANCHORS[zone][1])
        if dx < (.060 if zone != "CR" else .075) and dy < (.085 if zone != "CR" else .070):
            grouped[zone].append(d)
    for zone, items in grouped.items():
        items.sort(key=lambda d: (d.center[0], d.center[1]))
        unique=[]
        for item in items:
            if not any(abs(item.center[0]-old.center[0]) < .012*w and abs(item.center[1]-old.center[1]) < .020*h for old in unique):
                unique.append(item)
        grouped[zone]=unique[:7]
    return grouped
