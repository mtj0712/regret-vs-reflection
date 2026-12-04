# Strategy tables, exact evaluation, averaging and feedback.

import functools
import math

import numpy as np
import pyspiel
from open_spiel.python import policy as policy_lib
from open_spiel.python.algorithms import exploitability as _expl

import games  # noqa: F401  (registers the variant)

# Info states and tables


@functools.lru_cache(maxsize=None)
def _template(game_str):
  return policy_lib.TabularPolicy(pyspiel.load_game(game_str))


def _new_tabular(game):
  return _template(str(game)).__copy__()


@functools.lru_cache(maxsize=None)
def _infostate_info(game_str):
  tp = _template(game_str)
  rows = []
  for key, idx in tp.state_lookup.items():
    st = tp.states[idx]
    p = st.current_player()
    la = list(st.legal_actions())
    names = [st.action_to_string(p, a).lower() for a in la]
    rows.append((key, p, tuple(la), tuple(names)))
  rows.sort(key=lambda r: (r[1], len(r[0]), r[0]))  # P1 rows first
  return tuple(rows)


def infostate_info(game):
  # [(key, player, legal_actions, action_names)], P1 info states first.
  return _infostate_info(str(game))


def uniform_table(game):
  return {k: {n: 1.0 / len(names) for n in names}
          for k, _, _, names in infostate_info(game)}


def table_to_policy(game, table, strict=False):
  # Strategy table -> (TabularPolicy, issues), repairing and logging bad input.
  tp = _new_tabular(game)
  issues = []
  for key, _, la, names in infostate_info(game):
    idx = tp.state_lookup[key]
    row = table.get(key) if isinstance(table, dict) else None
    probs = np.zeros(len(la))
    if not isinstance(row, dict):
      issues.append(f"{key}: missing -> uniform")
      probs[:] = 1.0 / len(la)
    else:
      lowered = {str(a).strip().lower(): v for a, v in row.items()}
      for j, n in enumerate(names):
        v = lowered.get(n, 0.0)
        try:
          v = float(v)
        except (TypeError, ValueError):
          issues.append(f"{key}: non-numeric {n}={v!r} -> 0")
          v = 0.0
        if not math.isfinite(v) or v < 0:
          issues.append(f"{key}: invalid {n}={v} -> 0")
          v = 0.0
        probs[j] = v
      extra = set(lowered) - set(names)
      if extra:
        issues.append(f"{key}: unknown actions {sorted(extra)} ignored")
      s = probs.sum()
      if s <= 0:
        issues.append(f"{key}: all zero -> uniform")
        probs[:] = 1.0 / len(la)
      else:
        if abs(s - 1.0) > 1e-3:
          issues.append(f"{key}: sum={s:.3f} -> renormalized")
        probs /= s
    tp.action_probability_array[idx, :] = 0.0
    tp.action_probability_array[idx, list(la)] = probs
  if strict and issues:
    raise ValueError("; ".join(issues))
  return tp, issues


def policy_to_table(game, pol, digits=6):
  # Any OpenSpiel policy (tabular, MCCFR average, ...) -> strategy table.
  tp = _template(str(game))
  table = {}
  for key, p, la, names in infostate_info(game):
    st = tp.states[tp.state_lookup[key]]
    ap = pol.action_probabilities(st, p)
    table[key] = {n: round(float(ap.get(a, 0.0)), digits)
                  for a, n in zip(la, names)}
  return table


def as_policy(game, x):
  return table_to_policy(game, x)[0] if isinstance(x, dict) else x


# Exact evaluation


def exploitability(game, x):
  # OpenSpiel exploitability = NashConv / 2 (2-player zero-sum); 0 at Nash.
  return float(_expl.exploitability(game, as_policy(game, x)))


@functools.lru_cache(maxsize=None)
def _uniform_expl(game_str):
  g = pyspiel.load_game(game_str)
  return float(_expl.exploitability(g, policy_lib.TabularPolicy(g)))


def uniform_exploitability(game):
  return _uniform_expl(str(game))


def normalized_exploitability(game, x):
  # Exploitability / exploitability(uniform random): 1 = random, 0 = Nash.
  return exploitability(game, x) / uniform_exploitability(game)


def _walk(game, pol):
  # One pass over the full tree under pol; returns ({key: stats}, root values).
  stats = {}
  n = game.num_players()

  def rec(state, reach):
    if state.is_terminal():
      return np.asarray(state.returns(), dtype=float)
    if state.is_chance_node():
      v = np.zeros(n)
      for a, pr in state.chance_outcomes():
        r = reach.copy()
        r[-1] *= pr
        v += pr * rec(state.child(a), r)
      return v
    p = state.current_player()
    key = state.information_state_string(p)
    la = state.legal_actions()
    ap = pol.action_probabilities(state, p)
    probs = np.array([ap.get(a, 0.0) for a in la], dtype=float)
    v = np.zeros(n)
    child_p = np.zeros(len(la))
    for j, (a, pa) in enumerate(zip(la, probs)):
      r = reach.copy()
      r[p] *= pa
      cv = rec(state.child(a), r)
      child_p[j] = cv[p]
      v += pa * cv
    cf = float(np.prod(np.delete(reach, p)))
    s = stats.get(key)
    if s is None:
      s = stats[key] = {"player": p, "own_reach": float(reach[p]),
                        "cf_reach": 0.0, "cfv": np.zeros(len(la)),
                        "probs": probs}
    s["cf_reach"] += cf
    s["cfv"] += cf * child_p
    return v

  root = rec(game.new_initial_state(), np.ones(n + 1))
  return stats, root


def exact_feedback(game, x):
  # 'Exact action values' feedback: reach, q, value and regret per info state.
  stats, root = _walk(game, as_policy(game, x))
  fb = {}
  for key, p, _, names in infostate_info(game):
    s = stats[key]
    if s["cf_reach"] > 1e-12:
      q = s["cfv"] / s["cf_reach"]
      v = float(np.dot(s["probs"], q))
      fb[key] = {"player": p, "reach": s["cf_reach"], "value": v,
                 "q": {nm: float(x) for nm, x in zip(names, q)},
                 "regret": {nm: float(x - v) for nm, x in zip(names, q)}}
    else:
      fb[key] = {"player": p, "reach": 0.0, "value": None, "q": None,
                 "regret": None}
  return fb, root.tolist()


def running_averages(game, tables, weights=None):
  # Reach-weighted running averages, i.e. how CFR averages its iterates.
  infos = infostate_info(game)
  num = {k: np.zeros(len(la)) for k, _, la, _ in infos}
  den = {k: 0.0 for k, _, _, _ in infos}
  plain = {k: np.zeros(len(la)) for k, _, la, _ in infos}
  out = []
  for t, tab in enumerate(tables):
    w = 1.0 if weights is None else float(weights[t])
    stats, _ = _walk(game, as_policy(game, tab))
    for k, _, _, _ in infos:
      r = w * stats[k]["own_reach"]
      num[k] += r * stats[k]["probs"]
      den[k] += r
      plain[k] += stats[k]["probs"]
    avg = {}
    for k, _, _, names in infos:
      probs = num[k] / den[k] if den[k] > 0 else plain[k] / (t + 1)
      avg[k] = {nm: float(x) for nm, x in zip(names, probs)}
    out.append(avg)
  return out


def table_distance(a, b):
  # Mean total-variation distance between two tables (0 = identical).
  ds = []
  for k in a:
    if k in b:
      ds.append(0.5 * sum(abs(a[k].get(n, 0.0) - b[k].get(n, 0.0))
                          for n in set(a[k]) | set(b[k])))
  return float(np.mean(ds)) if ds else float("nan")


# Sampled feedback


def sample_hands(game, x, n, rng):
  # Play n self-play hands with the table in both seats.
  pol = as_policy(game, x)
  hands = []
  for _ in range(n):
    s = game.new_initial_state()
    while not s.is_terminal():
      if s.is_chance_node():
        outs, ps = zip(*s.chance_outcomes())
        a = outs[rng.choice(len(outs), p=np.asarray(ps) / sum(ps))]
      else:
        ap = pol.action_probabilities(s, s.current_player())
        acts = list(ap)
        pr = np.array([ap[a] for a in acts], dtype=float)
        a = acts[rng.choice(len(acts), p=pr / pr.sum())]
      s.apply_action(int(a))
    hands.append({"history": list(s.history()), "returns": list(s.returns())})
  return hands


# Kuhn-family helpers (kuhn, kuhn4): text for prompts, dominated actions


def is_kuhn_family(game):
  return game.get_type().short_name in ("kuhn_poker", "python_kuhn_variant")


def kuhn_params(game):
  p = game.get_parameters()
  return int(p.get("num_cards", 3)), int(p.get("bet", 1))


def card_name(game, c):
  n, _ = kuhn_params(game)
  names = "JQKA" if n == 4 else ("JQK" if n == 3 else None)
  return names[c] if names else f"card{c}"


def rules_text(game):
  n, bet = kuhn_params(game)
  order = " < ".join(card_name(game, c) for c in range(n))
  return (
      f"Two players, P1 and P2. Deck of {n} cards ranked {order}. Each player "
      f"antes 1 chip and gets one private card. P1 acts first: 'pass' "
      f"(check) or 'bet' ({bet} chip{'s' if bet > 1 else ''}). "
      f"If P1 checks, P2 may 'pass' (check; showdown, higher card wins 1) or "
      f"'bet' {bet}; facing that bet P1 may 'pass' (fold, loses 1) or 'bet' "
      f"(call; showdown, higher card wins {1 + bet}). If P1 bets, P2 may "
      f"'pass' (fold, loses 1) or 'bet' (call; showdown for {1 + bet}). "
      f"Zero-sum: one player's win is the other's loss.")


def describe_infostate(game, key):
  card, hist = card_name(game, int(key[0])), key[1:]
  _, bet = kuhn_params(game)
  return {
      "": f"P1 holds {card}, first to act. pass=check, bet=bet {bet}.",
      "p": f"P2 holds {card}; P1 checked. pass=check (showdown), bet=bet {bet}.",
      "b": f"P2 holds {card}; P1 bet. pass=fold, bet=call.",
      "pb": f"P1 holds {card}; P1 checked and P2 bet. pass=fold, bet=call.",
  }.get(hist, f"holds {card}, history {hist!r}")


def describe_hand(game, hand):
  h, r = hand["history"], hand["returns"]
  words = {"": ["checks", "bets"], "b": ["folds", "calls"],
           "p": ["checks", "bets"], "pb": ["folds", "calls"]}
  seq, parts = "", []
  for i, a in enumerate(h[2:]):
    parts.append(f"P{1 + i % 2} {words[seq][a]}")
    seq += "pb"[a]
  return (f"P1 {card_name(game, h[0])}, P2 {card_name(game, h[1])}: "
          f"{', '.join(parts)} -> P1 {r[0]:+g}, P2 {r[1]:+g}")


def dominated_actions(game):
  # (key, action) pairs no sensible strategy plays, Kuhn family only.
  if not is_kuhn_family(game):
    return []
  n, _ = kuhn_params(game)
  top, bot = n - 1, 0
  return [(f"{top}b", "pass"), (f"{top}pb", "pass"),
          (f"{bot}b", "bet"), (f"{bot}pb", "bet"), (f"{top}p", "pass")]


def dominated_mass(game, table):
  # Mean probability placed on dominated actions (0 = none).
  pairs = dominated_actions(game)
  if not pairs:
    return float("nan")
  return float(np.mean([table[k].get(a, 0.0) for k, a in pairs]))


def pure_row_share(table, threshold=0.95):
  # Share of rows that are (nearly) pure: max probability >= threshold.
  return float(np.mean([max(r.values()) >= threshold for r in table.values()]))


# Self-test


def _selftest():
  from open_spiel.python.algorithms import cfr

  for alias in ["kuhn", "kuhn4"]:
    game = games.load(alias)
    # 1) Table round trip keeps exploitability.
    tp = cfr.CFRSolver(game)
    for _ in range(10):
      tp.evaluate_and_update_policy()
    t = policy_to_table(game, tp.average_policy())
    e1 = exploitability(game, tp.average_policy())
    e2 = exploitability(game, t)
    assert abs(e1 - e2) < 1e-4, (e1, e2)

    # 2) Regret matching on exact_feedback reproduces simultaneous CFR, and
    # running_averages reproduces CFR's average policy.
    sim = cfr._CFRSolver(game, regret_matching_plus=False,  # pylint: disable=protected-access
                         alternating_updates=False, linear_averaging=False)
    cum = {k: np.zeros(len(la)) for k, _, la, _ in infostate_info(game)}
    iterates = []
    cur = uniform_table(game)
    for _ in range(15):
      iterates.append(cur)
      fb, _ = exact_feedback(game, cur)
      sim.evaluate_and_update_policy()
      nxt = {}
      for k, _, _, names in infostate_info(game):
        if fb[k]["reach"] > 0:
          cum[k] += fb[k]["reach"] * np.array([fb[k]["regret"][nm] for nm in names])
        pos = np.maximum(cum[k], 0)
        probs = pos / pos.sum() if pos.sum() > 0 else np.ones(len(names)) / len(names)
        nxt[k] = {nm: float(x) for nm, x in zip(names, probs)}
      cur = nxt
    ref_cur = policy_to_table(game, sim.current_policy(), digits=12)
    assert table_distance(cur, ref_cur) < 1e-6, table_distance(cur, ref_cur)
    avg = running_averages(game, iterates)[-1]
    ref_avg = policy_to_table(game, sim.average_policy(), digits=12)
    assert table_distance(avg, ref_avg) < 1e-6, table_distance(avg, ref_avg)

    # 3) Sampled hands look sane.
    hands = sample_hands(game, uniform_table(game), 3, np.random.default_rng(0))
    print(f"[{alias}] uniform expl={uniform_exploitability(game):.4f}  "
          f"infostates={len(infostate_info(game))}  e.g. "
          f"{describe_hand(game, hands[0])}")
  print("policy_tools self-test passed: feedback = CFR's information, "
        "averaging = CFR's averaging.")


if __name__ == "__main__":
  _selftest()
