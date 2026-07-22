"""Sistemas de contagem e composição do shoe."""
from collections import Counter

SYSTEMS = {
    "Hi-Lo": {"2":1,"3":1,"4":1,"5":1,"6":1,"7":0,"8":0,"9":0,"10":-1,"J":-1,"Q":-1,"K":-1,"A":-1},
    "KO": {"2":1,"3":1,"4":1,"5":1,"6":1,"7":1,"8":0,"9":0,"10":-1,"J":-1,"Q":-1,"K":-1,"A":-1},
    "Hi-Opt II": {"2":1,"3":1,"4":2,"5":2,"6":1,"7":1,"8":0,"9":0,"10":-2,"J":-2,"Q":-2,"K":-2,"A":0},
    "Omega II": {"2":1,"3":1,"4":2,"5":2,"6":2,"7":1,"8":0,"9":-1,"10":-2,"J":-2,"Q":-2,"K":-2,"A":0},
    "Wong Halves": {"2":.5,"3":1,"4":1,"5":1.5,"6":1,"7":.5,"8":0,"9":-.5,"10":-1,"J":-1,"Q":-1,"K":-1,"A":-1},
}

def summary(history, decks=8):
    seen=Counter(history); remaining=max(0,decks*52-len(history)); decks_left=max(remaining/52,.25)
    counts={name:sum(weights.get(rank,0) for rank in history) for name,weights in SYSTEMS.items()}
    low=sum(max(0,decks*4-seen[r]) for r in ("2","3","4","5","6"))
    neutral=sum(max(0,decks*4-seen[r]) for r in ("7","8","9"))
    high=sum(max(0,decks*4-seen[r]) for r in ("10","J","Q","K","A"))
    total=max(low+neutral+high,1)
    return {"remaining":remaining,"decks_left":decks_left,"counts":counts,"true":counts["Hi-Lo"]/decks_left,
            "low":low,"neutral":neutral,"high":high,"p_low":100*low/total,"p_neutral":100*neutral/total,"p_high":100*high/total}
