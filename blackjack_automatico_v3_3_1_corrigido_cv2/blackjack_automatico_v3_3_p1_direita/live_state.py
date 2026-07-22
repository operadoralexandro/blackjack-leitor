"""Estado puro das caixas; separado da interface para testes."""

class ZoneState:
    def __init__(self):
        self.visible: list[str] = []
        self.candidate: tuple[str, ...] = ()
        self.streak = 0
        self.blank_streak = 0

    def update(self, ranks: list[str], stable_frames: int = 2) -> list[str]:
        current = tuple(ranks)
        if not current:
            self.blank_streak += 1
            self.candidate, self.streak = (), 0
            if self.blank_streak >= 3:
                self.visible = []
            return []
        self.blank_streak = 0
        if current == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak = current, 1
        if self.streak < stable_frames:
            return []
        old, new = list(self.visible), list(current)
        if new == old:
            return []
        if old and new[:len(old)] != old:
            return []
        added = new[len(old):]
        self.visible = new
        return added
