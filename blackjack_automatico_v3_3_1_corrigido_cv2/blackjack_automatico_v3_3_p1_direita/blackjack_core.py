"""Núcleo do Treinador Free Bet Blackjack.

Este módulo não captura tela, não controla navegador e não realiza apostas.
Ele existe para simulação offline com créditos fictícios.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Iterable


RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
SUITS = ("♠", "♥", "♦", "♣")
TEN_RANKS = {"10", "J", "Q", "K"}


@dataclass(frozen=True)
class Card:
    rank: str
    suit: str

    @property
    def blackjack_value(self) -> int:
        if self.rank == "A":
            return 11
        if self.rank in TEN_RANKS:
            return 10
        return int(self.rank)

    @property
    def hi_lo_value(self) -> int:
        if self.rank in {"2", "3", "4", "5", "6"}:
            return 1
        if self.rank in {"10", "J", "Q", "K", "A"}:
            return -1
        return 0

    def __str__(self) -> str:
        return f"{self.rank}{self.suit}"


def hand_value(cards: Iterable[Card]) -> tuple[int, bool]:
    """Retorna (total, suave). Um total é suave quando um Ás ainda vale 11."""
    cards = list(cards)
    total = sum(card.blackjack_value for card in cards)
    aces = sum(card.rank == "A" for card in cards)
    while total > 21 and aces:
        total -= 10
        aces -= 1
    return total, bool(aces)


def is_blackjack(cards: Iterable[Card]) -> bool:
    cards = list(cards)
    return len(cards) == 2 and hand_value(cards)[0] == 21


def dealer_key(card: Card) -> int:
    return 11 if card.rank == "A" else card.blackjack_value


@dataclass
class Shoe:
    decks: int = 8
    rng: random.Random = field(default_factory=random.Random)
    cards: list[Card] = field(init=False, default_factory=list)
    running_count: int = field(init=False, default=0)
    exposed_cards: int = field(init=False, default=0)
    _counted_ids: set[int] = field(init=False, default_factory=set)

    def __post_init__(self) -> None:
        if self.decks < 1:
            raise ValueError("A quantidade de baralhos precisa ser positiva.")
        self.shuffle()

    def shuffle(self) -> None:
        self.cards = [
            Card(rank, suit)
            for _ in range(self.decks)
            for suit in SUITS
            for rank in RANKS
        ]
        self.rng.shuffle(self.cards)
        self.running_count = 0
        self.exposed_cards = 0
        self._counted_ids.clear()

    def draw(self, exposed: bool = True) -> Card:
        if not self.cards:
            raise RuntimeError("O sapato está vazio.")
        card = self.cards.pop()
        if exposed:
            self.expose(card)
        return card

    def expose(self, card: Card) -> None:
        identity = id(card)
        if identity in self._counted_ids:
            return
        self._counted_ids.add(identity)
        self.running_count += card.hi_lo_value
        self.exposed_cards += 1

    @property
    def decks_remaining(self) -> float:
        return max(len(self.cards) / 52.0, 0.25)

    @property
    def true_count(self) -> float:
        return self.running_count / self.decks_remaining

    @property
    def penetration(self) -> float:
        total = self.decks * 52
        return 1.0 - (len(self.cards) / total)

    def entry_signal(self, threshold: float = 2.0, minimum_seen: int = 26) -> str:
        if self.exposed_cards < minimum_seen:
            return "AGUARDAR"
        return "ENTRAR" if self.true_count >= threshold else "AGUARDAR"


@dataclass
class Hand:
    cards: list[Card]
    risk: float
    payout_unit: float
    free_hand: bool = False
    from_split: bool = False
    doubled: bool = False
    finished: bool = False
    result: str = ""

    @property
    def total(self) -> int:
        return hand_value(self.cards)[0]

    @property
    def soft(self) -> bool:
        return hand_value(self.cards)[1]

    @property
    def bust(self) -> bool:
        return self.total > 21

    @property
    def natural(self) -> bool:
        return is_blackjack(self.cards) and not self.from_split

    @property
    def pair(self) -> bool:
        return len(self.cards) == 2 and self.cards[0].blackjack_value == self.cards[1].blackjack_value

    @property
    def free_split_available(self) -> bool:
        return self.pair and self.cards[0].blackjack_value != 10

    @property
    def free_double_available(self) -> bool:
        total, soft = hand_value(self.cards)
        return len(self.cards) == 2 and not soft and total in {9, 10, 11}

    def label(self) -> str:
        total, soft = hand_value(self.cards)
        suffix = " suave" if soft else ""
        return f"{'  '.join(map(str, self.cards))}  = {total}{suffix}"


def recommend_action(hand: Hand, dealer_up: Card, allow_free_split: bool = True) -> tuple[str, str]:
    """Estratégia educativa simplificada para Free Bet Blackjack.

    Prioriza toda divisão grátis elegível e toda dobra grátis em 9, 10 ou 11.
    As demais decisões usam uma tabela básica de 4–8 baralhos, dealer H17.
    """
    total, soft = hand_value(hand.cards)
    dealer = dealer_key(dealer_up)

    if hand.free_split_available and allow_free_split:
        return "DIVIDIR GRÁTIS", "Par elegível para a divisão grátis da modalidade."
    if hand.free_double_available:
        return "DOBRAR GRÁTIS", "Total duro 9, 10 ou 11: a modalidade oferece dobra grátis."

    if total >= 21:
        return "PARAR", "A mão já chegou a 21." if total == 21 else "A mão estourou."

    if soft and len(hand.cards) >= 2:
        # Tabela H17 multi-deck: quando a dobra não é grátis/possível, a ação
        # retorna ao equivalente pedir/parar.
        if total >= 19:
            return "PARAR", "Total suave forte."
        if total == 18:
            if dealer in {2, 7, 8}:
                return "PARAR", "18 suave é suficiente contra esta carta."
            return "PEDIR", "18 suave precisa melhorar contra esta carta."
        return "PEDIR", "Total suave baixo; o Ás protege contra estouro imediato."

    if total >= 17:
        return "PARAR", "Total duro de 17 ou mais."
    if 13 <= total <= 16:
        if dealer in {2, 3, 4, 5, 6}:
            return "PARAR", "O crupiê mostra uma carta vulnerável."
        return "PEDIR", "O crupiê mostra uma carta forte."
    if total == 12:
        if dealer in {4, 5, 6}:
            return "PARAR", "Contra 4, 5 ou 6, aguarda-se o crupiê."
        return "PEDIR", "Contra esta carta, 12 normalmente precisa melhorar."
    return "PEDIR", "Total duro baixo."


class FreeBetGame:
    """Simulador de uma posição, com suporte a mãos criadas por divisão."""

    def __init__(self, decks: int = 8, starting_credits: float = 1000.0, seed: int | None = None):
        self.shoe = Shoe(decks=decks, rng=random.Random(seed))
        self.balance = float(starting_credits)
        self.base_bet = 10.0
        self.hands: list[Hand] = []
        self.dealer_cards: list[Card] = []
        self.dealer_hole_exposed = False
        self.current_hand = 0
        self.round_active = False
        self.messages: list[str] = []

    def new_shoe(self) -> None:
        if self.round_active:
            raise RuntimeError("Finalize a rodada antes de embaralhar.")
        self.shoe.shuffle()
        self.messages = ["Novo sapato: 8 baralhos e contagem zerada."]

    def start_round(self, bet: float) -> None:
        if self.round_active:
            raise RuntimeError("A rodada atual ainda não terminou.")
        if bet <= 0:
            raise ValueError("A aposta fictícia precisa ser maior que zero.")
        if bet > self.balance:
            raise ValueError("Créditos fictícios insuficientes.")
        if len(self.shoe.cards) < 80:
            self.shoe.shuffle()
            self.messages = ["Poucas cartas: novo sapato automático."]
        else:
            self.messages = []

        self.base_bet = float(bet)
        self.balance -= bet
        self.hands = [Hand(cards=[], risk=bet, payout_unit=bet)]
        self.dealer_cards = []
        self.dealer_hole_exposed = False
        self.current_hand = 0
        self.round_active = True

        self.hands[0].cards.append(self.shoe.draw(exposed=True))
        self.dealer_cards.append(self.shoe.draw(exposed=True))
        self.hands[0].cards.append(self.shoe.draw(exposed=True))
        self.dealer_cards.append(self.shoe.draw(exposed=False))

        if self.hands[0].natural:
            self.hands[0].finished = True
            self._finish_if_ready()

    @property
    def active_hand(self) -> Hand | None:
        if not self.round_active or not self.hands:
            return None
        return self.hands[self.current_hand]

    @property
    def dealer_up(self) -> Card | None:
        return self.dealer_cards[0] if self.dealer_cards else None

    def recommendation(self) -> tuple[str, str]:
        if not self.round_active or self.active_hand is None or self.dealer_up is None:
            return "—", "Inicie uma rodada de treino."
        return recommend_action(self.active_hand, self.dealer_up, allow_free_split=len(self.hands) < 4)

    def hit(self) -> None:
        hand = self._require_active_hand()
        hand.cards.append(self.shoe.draw(exposed=True))
        if hand.total >= 21:
            hand.finished = True
            hand.result = "ESTOUROU" if hand.bust else "21"
            self._advance()

    def stand(self) -> None:
        hand = self._require_active_hand()
        hand.finished = True
        self._advance()

    def double(self) -> None:
        hand = self._require_active_hand()
        if len(hand.cards) != 2:
            raise RuntimeError("Só é possível dobrar nas duas primeiras cartas.")
        if hand.free_double_available:
            hand.payout_unit *= 2
            hand.doubled = True
            self.messages.append("Dobra grátis aplicada: nenhum crédito adicional foi retirado.")
        else:
            extra = self.base_bet
            if self.balance < extra:
                raise RuntimeError("Créditos fictícios insuficientes para a dobra paga.")
            self.balance -= extra
            hand.risk += extra
            hand.payout_unit *= 2
            hand.doubled = True
            self.messages.append("Dobra paga aplicada no treino.")
        hand.cards.append(self.shoe.draw(exposed=True))
        hand.finished = True
        if hand.bust:
            hand.result = "ESTOUROU"
        self._advance()

    def split(self) -> None:
        hand = self._require_active_hand()
        if not hand.pair:
            raise RuntimeError("A divisão exige duas cartas do mesmo valor.")
        if hand.cards[0].blackjack_value == 10:
            raise RuntimeError("Cartas de valor 10 não têm divisão grátis nesta modalidade.")
        if len(self.hands) >= 4:
            raise RuntimeError("Limite de quatro mãos no treinador.")

        splitting_aces = hand.cards[0].rank == "A"
        second_card = hand.cards.pop()
        hand.from_split = True
        new_hand = Hand(
            cards=[second_card],
            risk=0.0,
            payout_unit=self.base_bet,
            free_hand=True,
            from_split=True,
        )
        hand.cards.append(self.shoe.draw(exposed=True))
        new_hand.cards.append(self.shoe.draw(exposed=True))
        self.hands.insert(self.current_hand + 1, new_hand)
        self.messages.append("Divisão grátis: a nova mão usa uma ficha virtual da casa.")
        if splitting_aces:
            hand.finished = True
            new_hand.finished = True
            self.messages.append("Áses divididos recebem somente uma carta adicional por mão.")
            self._advance()

    def _require_active_hand(self) -> Hand:
        hand = self.active_hand
        if hand is None or hand.finished:
            raise RuntimeError("Não há mão ativa para essa ação.")
        return hand

    def _advance(self) -> None:
        for index in range(self.current_hand + 1, len(self.hands)):
            if not self.hands[index].finished:
                self.current_hand = index
                return
        self._finish_if_ready()

    def _finish_if_ready(self) -> None:
        if any(not hand.finished for hand in self.hands):
            return
        self._play_dealer()
        self._settle()
        self.round_active = False

    def _play_dealer(self) -> None:
        if not self.dealer_hole_exposed:
            self.shoe.expose(self.dealer_cards[1])
            self.dealer_hole_exposed = True
        while True:
            total, soft = hand_value(self.dealer_cards)
            if total < 17 or (total == 17 and soft):
                self.dealer_cards.append(self.shoe.draw(exposed=True))
                continue
            return

    def _settle(self) -> None:
        dealer_total, _ = hand_value(self.dealer_cards)
        dealer_blackjack = is_blackjack(self.dealer_cards)

        for hand in self.hands:
            if hand.bust:
                hand.result = "PERDEU — estouro"
                continue
            if hand.natural:
                if dealer_blackjack:
                    self.balance += hand.risk
                    hand.result = "EMPATE — blackjack"
                else:
                    self.balance += hand.risk + (1.5 * self.base_bet)
                    hand.result = "GANHOU — blackjack 3:2"
                continue
            if dealer_blackjack:
                hand.result = "PERDEU — blackjack do crupiê"
                continue
            if dealer_total == 22:
                self.balance += hand.risk
                hand.result = "EMPATE — regra Push 22"
                continue
            if dealer_total > 22 or hand.total > dealer_total:
                self.balance += hand.risk + hand.payout_unit
                hand.result = "GANHOU"
            elif hand.total == dealer_total:
                self.balance += hand.risk
                hand.result = "EMPATE"
            else:
                hand.result = "PERDEU"


def format_cards(cards: Iterable[Card]) -> str:
    return "  ".join(map(str, cards)) or "—"
