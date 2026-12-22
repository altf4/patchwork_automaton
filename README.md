# Servo

<a href="https://scryfall.com/card/tkld/4/servo">
  <img align="right" width="136" src="docs/images/servo-token.jpg"
       alt="A golden Servo drawing a ribbon of light, from Kaladesh token #4"
       title="Servo · Kaladesh #4 · Art by Igor Kieryluk · © 2016 Wizards of the Coast">
</a>

Servo is an experimental AI player for *Magic: The Gathering*.
The same bot plays a wide range of Standard decks, from aggressive decks
that try to win in a few turns to control decks built for a long game.

The bot learns from self-play, using the results of those games to predict
which decisions help it win. During a game, it can also try out several
moves before committing to one.

## Should it attack?

The opponent has no creatures on the battlefield. Attacking looks like free
damage. But the opponent has mana available and cards in hand. They might
cast a creature during combat and block. Even if the attack gets through,
the attacker might be needed on defense next turn.

Suppose the bot’s neural network proposes attacking. A
[second network](src/servo/belief/shared/) uses clues like
the lands the opponent has played and the spells they’ve cast to estimate
what might be in their deck and hand. It can only use information available
to the player.

The bot then uses [RustMage](https://github.com/altf4/rustmage), a Magic
rules engine, to [look ahead](native/belief-search/src/planner.rs). It tries
attacking and holding back against the same set of plausible hands and draw
orders. After a few moves in each simulation, it estimates its chances of
winning from the resulting position. It sticks with the attack unless
holding back has a clear advantage on average.

## The software behind the games

The [Python library](src/servo/) gives scripted and learned
players a common way to see the game and choose legal actions across Magic
Online, XMage, and RustMage. The [Rust search player](native/belief-search/)
uses RustMage for the simulations and games described here. The
[training code](native/search-learner/) uses completed self-play games to
update the networks.

## Python setup

From the repository root, run `python3 -m pip install -e .` and use
`import servo`. Project-specific environment variables now use the
`SERVO_` prefix. If you use [native playback](benchmarks/direct-standard/README.md),
rebuild the libraries so their filenames match the Python loaders.
