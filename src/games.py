# Game registry: aliases kuhn, kuhn4 (4-card Kuhn variant) and leduc.

import numpy as np
import pyspiel

PASS, BET = 0, 1

GAMES = {
    "kuhn": "kuhn_poker",
    "kuhn4": "python_kuhn_variant(num_cards=4,bet=2)",
    "leduc": "leduc_poker",
}

_DEFAULT_PARAMS = {"num_cards": 4, "bet": 2}

_GAME_TYPE = pyspiel.GameType(
    short_name="python_kuhn_variant",
    long_name="Kuhn poker variant (N cards, configurable bet)",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
    information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
    utility=pyspiel.GameType.Utility.ZERO_SUM,
    reward_model=pyspiel.GameType.RewardModel.TERMINAL,
    max_num_players=2,
    min_num_players=2,
    provides_information_state_string=True,
    provides_information_state_tensor=False,
    provides_observation_string=True,
    provides_observation_tensor=False,
    parameter_specification=_DEFAULT_PARAMS,
)


class KuhnVariantGame(pyspiel.Game):
  # 2-player, one card each from an N-card deck, one betting round.

  def __init__(self, params=None):
    params = {**_DEFAULT_PARAMS, **(params or {})}
    self.num_cards = int(params["num_cards"])
    self.bet = int(params["bet"])
    info = pyspiel.GameInfo(
        num_distinct_actions=2,
        max_chance_outcomes=self.num_cards,
        num_players=2,
        min_utility=-(1.0 + self.bet),
        max_utility=1.0 + self.bet,
        utility_sum=0.0,
        max_game_length=3)
    super().__init__(_GAME_TYPE, info, params)

  def new_initial_state(self):
    return KuhnVariantState(self)

  def make_py_observer(self, iig_obs_type=None, params=None):
    return _Observer(iig_obs_type)


class KuhnVariantState(pyspiel.State):

  def __init__(self, game):
    super().__init__(game)
    self._n = game.num_cards
    self._bet = game.bet
    self.cards = []
    self.bets = []          # sequence of PASS/BET
    self.pot = [1.0, 1.0]   # antes
    self._over = False
    self._next = 0

  def current_player(self):
    if self._over:
      return pyspiel.PlayerId.TERMINAL
    if len(self.cards) < 2:
      return pyspiel.PlayerId.CHANCE
    return self._next

  def _legal_actions(self, player):
    return [PASS, BET]

  def chance_outcomes(self):
    left = [c for c in range(self._n) if c not in self.cards]
    return [(c, 1.0 / len(left)) for c in left]

  def _apply_action(self, action):
    if self.is_chance_node():
      self.cards.append(action)
      return
    facing_bet = self.pot[0] != self.pot[1]
    self.bets.append(action)
    if action == BET:
      self.pot[self._next] += self._bet
    self._next = 1 - self._next
    if facing_bet:                       # call or fold ends the hand
      self._over = True
    elif len(self.bets) == 2 and self.bets == [PASS, PASS]:
      self._over = True                  # check-check showdown

  def _action_to_string(self, player, action):
    if player == pyspiel.PlayerId.CHANCE:
      return f"Deal:{action}"
    return "Pass" if action == PASS else "Bet"

  def is_terminal(self):
    return self._over

  def returns(self):
    if not self._over:
      return [0.0, 0.0]
    p0, p1 = self.pot
    if p0 > p1:      # player 1 folded
      return [p1, -p1]
    if p1 > p0:      # player 0 folded
      return [-p0, p0]
    win = p0         # showdown
    return [win, -win] if self.cards[0] > self.cards[1] else [-win, win]

  def history_letters(self):
    return "".join("pb"[a] for a in self.bets)

  def __str__(self):
    return "".join(str(c) for c in self.cards) + self.history_letters()


class _Observer:
  # Strings only: info state = own card + betting history, e.g. '3pb'.

  def __init__(self, iig_obs_type):
    self.iig_obs_type = iig_obs_type
    self.tensor = np.zeros(0, np.float32)
    self.dict = {}

  def set_from(self, state, player):
    pass

  def string_from(self, state, player):
    private = (self.iig_obs_type is None or self.iig_obs_type.private_info !=
               pyspiel.PrivateInfoType.NONE)
    card = str(state.cards[player]) if private and len(state.cards) > player else ""
    return card + state.history_letters()


pyspiel.register_game(_GAME_TYPE, KuhnVariantGame)


def load(alias_or_name):
  # Load by alias ('kuhn', 'kuhn4', 'leduc') or any OpenSpiel game string.
  return pyspiel.load_game(GAMES.get(alias_or_name, alias_or_name))
