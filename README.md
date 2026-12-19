# Patchwork Automaton

Patchwork Automaton is an experimental AI player for *Magic: The Gathering*.
The same bot plays a wide range of Standard decks, from aggressive decks
that try to win in a few turns to control decks built for a long game.

The bot first learns to predict a human player’s next move from *MTG Arena*
replays. Then it plays against itself, using the results of those games to
learn which decisions help it win. During a game, it can also try out
several moves before committing to one.

## Should it attack?

The opponent has no creatures on the battlefield. Attacking looks like free
damage. But the opponent has mana available and cards in hand. They might
cast a creature during combat and block. Even if the attack gets through,
the attacker might be needed on defense next turn.

Suppose the bot’s neural network proposes attacking. A
[second network](src/patchwork_automaton/belief/shared/) uses clues like
the lands the opponent has played and the spells they’ve cast to estimate
what might be in their deck and hand. It can only use information available
to the player.

The bot then uses [RustMage](https://github.com/altf4/rustmage), a Magic
rules engine, to [look ahead](native/belief-search/src/planner.rs). It tries
attacking and holding back against the same set of plausible hands and draw
orders. After a few moves in each simulation, it estimates its chances of
winning from the resulting position. It sticks with the attack unless
holding back has a clear advantage on average.

## What the replays reveal

After 100,000 games of self-play, the bot won 6,944 of 10,000 games against
the version it started from. Both versions could look ahead. Each played
both sides of every matchup and took turns going first.

The stronger bot still passed up some good attacks. It called off 842 attacks
when the opponent had no creatures. A
[replay experiment](native/belief-search/src/attack_audit.rs) restored each
attack one at a time, then let both players continue as usual. Attacking
improved the bot’s score 90 times, hurt it 61 times, and made no difference
the other 691 times.

The experiments measure progress against earlier versions of the bot on
familiar Standard decks. How well it plays against people remains an open
question.

## The software behind the games

The [Python library](src/patchwork_automaton/) gives scripted and learned
players a common way to see the game and choose legal actions across Magic
Online, XMage, and RustMage. The [Rust search player](native/belief-search/)
uses RustMage for the simulations and games described here. The
[training code](native/search-learner/) uses completed self-play games to
update the networks.
