## Observations

*Indices below are zero-based.*

- **Channel 0 — agent: large weights trace a fixed maze, not an open arena.** The conspicuously large input-weight vectors occur at:
  - Rows **1 and 8:** columns **1–8**.
  - Rows **2 and 7:** columns **1, 4, 5, 8**.
  - Rows **3 and 6:** columns **1, 3, 4, 5, 6, 8**.
  - Rows **4 and 5:** columns **1, 2, 3, 6, 7, 8**.

  For example, at **(1,1)**, input 55 includes **−3.242, 3.377, −3.734, 4.081**. At **(2,4)**, input 120 includes **5.140, 4.144, 3.540**. Conversely, the agent weights at **(2,2)** and **(2,3)** remain small, mostly around hundredths. This strongly suggests a player navigating a fixed, symmetric corridor layout.

- **Channel 1 — moving objects: substantial weights occupy the same corridors.** At **(1,1)**, input 56 includes **2.453, 1.978, −1.619**; at **(2,4)**, input 121 includes **3.745, −2.862, −2.596**. These objects matter throughout the maze rather than along a single falling-object lane or ball trajectory. That fits roaming enemies.

- **Channel 2 — reward targets: generally weaker, but clearly structured at particular corridor locations.** Connections to first-layer unit 6 are **−1.490 at (1,1)**, **−2.361 at (1,2)**, **−1.905 at (1,3)**, and **−4.876 at (2,4)**. Other locations have different, often weaker features. This supports collectible targets within the maze; it does **not** establish their exact type or reward value. Weaker weights do not mean that collecting them is unimportant.

- **Channel 3 — obstacles: relatively small weights, including at the border and inferred internal walls.** For example, the obstacle vector at **(1,1)** begins **0.057, 0.106, 0.006, 0.008**; the border obstacle input at **(0,0)** has **−0.162** into unit 6. There is no comparable collection of multi-unit-magnitude obstacle weights. Crucially, this does **not** imply an obstacle-free game: a fixed maze supplies constant obstacle inputs, while its geometry can also be learned through position-dependent agent weights.

- **Channel 4 — previous frame: structured weights follow the traversable region.** Examples include **−1.316** into unit 9 at **(1,1)** and **−2.849** into that unit at **(1,8)**. At **(8,8)**, connections include **1.041** into unit 11 and **−1.255** into unit 26. Previous positions therefore provide potentially useful information, consistent with tracking movement through corridors. These weights alone do not prove a particular velocity-computation mechanism.

- **Outputs: all four movement directions have substantial, differentiated connections.** For example:
  - `W3[13] = [0.147, −2.190, 0.991, −1.094, 1.858]`
  - `W3[25] = [0.209, 1.893, −0.742, −2.491, −0.386]`

  The output biases are **[−0.873, 0.703, 0.712, 0.595, −0.092]**. Their additive contribution disfavors no-op relative to movement, especially up/down/left. Actual action probabilities still depend on the hidden activations; the biases are not action frequencies.

## Reasoning

The strongest evidence is the combination of **a fixed symmetric maze, a player and moving objects sharing its corridors, collectible targets, and four-directional control**.

That is characteristic of **Pac-Man**: the player collects pellets while navigating around moving ghosts.

Ordinary Pong, Breakout, and falling-object catch games are poor fits because their controlled object is usually confined to a row or column—not this corridor network. Standard Snake is a poorer fit because it does not normally combine a fixed internal maze with independently moving enemies. A static maze-navigation task explains the geometry but not the substantial moving-object features as naturally.

The weights cannot uniquely establish the original game’s name or distinguish every custom variant. Nevertheless, **Pac-Man-like maze collection with enemies** is a much stronger identification than those alternatives.

## Game

**A small grid-based Pac-Man variant.**

## Description

The agent moves through a fixed maze, collecting pellets or other reward targets while avoiding roaming ghosts. Collecting targets gives reward; clearing the maze may provide an additional completion reward, but that detail is not recoverable here.

## Confidence

**96%**