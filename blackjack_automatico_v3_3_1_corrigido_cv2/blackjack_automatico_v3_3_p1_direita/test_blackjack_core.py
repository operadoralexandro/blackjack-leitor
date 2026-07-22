import unittest

from blackjack_core import Card, FreeBetGame, Hand, Shoe, hand_value, recommend_action


def card(rank: str) -> Card:
    return Card(rank, "♠")


class CoreTests(unittest.TestCase):
    def test_hand_value_with_aces(self):
        self.assertEqual(hand_value([card("A"), card("7")]), (18, True))
        self.assertEqual(hand_value([card("A"), card("7"), card("8")]), (16, False))

    def test_hi_lo(self):
        self.assertEqual(card("2").hi_lo_value, 1)
        self.assertEqual(card("8").hi_lo_value, 0)
        self.assertEqual(card("K").hi_lo_value, -1)
        self.assertEqual(card("A").hi_lo_value, -1)

    def test_true_count(self):
        shoe = Shoe(decks=8)
        shoe.cards = shoe.cards[:208]
        shoe.running_count = 8
        self.assertAlmostEqual(shoe.true_count, 2.0)

    def test_free_split_recommendation(self):
        hand = Hand([card("8"), card("8")], risk=10, payout_unit=10)
        self.assertEqual(recommend_action(hand, card("10"))[0], "DIVIDIR GRÁTIS")

    def test_no_free_split_for_tens(self):
        hand = Hand([card("K"), card("Q")], risk=10, payout_unit=10)
        self.assertFalse(hand.free_split_available)
        self.assertEqual(recommend_action(hand, card("6"))[0], "PARAR")

    def test_free_double_recommendation(self):
        hand = Hand([card("5"), card("6")], risk=10, payout_unit=10)
        self.assertEqual(recommend_action(hand, card("A"))[0], "DOBRAR GRÁTIS")

    def test_round_deals_four_cards_and_hides_hole_count(self):
        game = FreeBetGame(seed=42)
        game.start_round(10)
        # Somente três cartas estão expostas no início.
        self.assertEqual(game.shoe.exposed_cards, 3)
        self.assertEqual(len(game.dealer_cards), 2)


if __name__ == "__main__":
    unittest.main()

