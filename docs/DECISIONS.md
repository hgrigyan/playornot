# What Hayk decided

Claude (an AI assistant by Anthropic) wrote all of the code. Hayk Grigoryan directed the project: picked the topic, gave ideas, chose between
options, questioned the results and tested the page. This list was made by reading back through the whole conversation.

## Hayk's own ideas

| Idea | What became of it |
|---|---|
| Ask about a game **close** to the ones you like. After a "no", **jump** to something far away that could still suit you | Became one of the five tested question strategies, and the one the web page uses. In the experiment, random questions beat it after 5 questions |
| "Played a lot" should depend on **the typical playtime of that game**, not on a fixed 10 hours | Used: at least twice the median, in the game's top 25%, and at least 2 hours |
| An answer for **"haven't played it, but I'd like to"** | Used on the page |
| An answer for **"haven't, and I don't want to"**. It is a real answer, but not a dislike, because you might like the game if you tried it | Used on the page. Such a game is never suggested, and the page shows how many similar players liked it |
| A like should count for more than just playing, and its weight should be **tuned instead of guessed** | Used: the weight is one of the settings found by random search |
| Let the VAE **work out hate-play itself** instead of multiplying two separate guesses | Used: it learns "played a lot" separately for disliked games. The finished VAE beats simple averages at this |
| Measure **how big luck is first**, and only then decide what counts as a win. Ask every strategy about the same players | Used for the question experiment, then for hate-play too |
| Recent reviews should **count more**, because taste changes | Tested fairly, did not help, left out |
| Compare the **computing cost** of the methods, not only their scores | Used: training time and memory are in the baseline table |
| Find non-games with a **list of words** such as "software" | Tested: more than half of what it flagged were real games. Steam's official genres are used instead |
| Fill in missing tags with a **small classifier**, and label the rest by hand | A public dataset filled nearly all gaps. The last 18 games were labelled by hand, and Hayk corrected two of them |

## The web page

Hayk's design:

- a minimal page with the title, one line about the VAE, and a box to type a game
- the first question comes after **one** game, not three
- **a cloud that shrinks** instead of a progress bar, made only of dots, with no game names around it
- a dark shape on purple that squeezes the dots together, with contour lines around it
- **a heartbeat**
- the size and architecture of the model shown on the page
- results only at the end, without the games you said you want to play
- the joke after five "never played it" in a row
- no typical "AI-looking" fonts

Found by playing it:

- it asked about games nobody knows, so now it asks about the 300 most famous ones
- the heartbeat was too strong at the start and touched the text box
- questions changed too abruptly, so now they fade
- it suggested games Hayk knew but never wanted to play, which led to the sixth answer

## Choices between options

Claude proposed the options here, and Hayk chose.

- **Steam taste with a VAE**, instead of Formula 1 laps or game covers, and after comparing the VAE with hyperbolic embeddings and neural cellular automata
- **Both** hate-play and the question experiment as main parts, with hate-play as the most important one
- Hide each player's **latest** reviews for testing, not random ones, after asking what is wrong with each split
- The question experiment is decided by **which games** a player picks next. Thumbs are the second score
- Every baseline gets **the same tuning** as the VAE. Matrix factorization was added, and no deep dive beyond that
- Dropout against memorising, and thumbs that start from simple averages
- Hours of older games are **not** used, although they would raise the hate-play score, because that would be peeking
- The genre test was **dropped**: not worth it
- The page runs in the browser, and was published after Hayk had played it

## Keeping it honest

- Asked for checks of leaks, bugs, and tests that were changed just to pass, several times
- Asked that failed ideas are not used, such as moving the cloud by hand
- Wanted every risky experiment on its own branch
