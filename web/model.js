// The trained VAE, running in plain JavaScript. Made by src/playornot/export_web.py, checked in web/tests/.

export const LIKED = "liked", DISLIKED = "disliked", UNKNOWN = "unknown";
export const AVOIDED = "avoided";   // "haven't, and I don't want to": moves the cloud like "never played it", see docs/design.md
const MOST_NO = 8;                  // the learned step was trained on up to this many "no"s
const PLAYED = 3;                   // games really played before there is anything to say about you

const heard = (answers) => answers.filter((a) => a.kind !== AVOIDED);
const thumbs = (answers) => answers.filter((a) => a.kind === LIKED || a.kind === DISLIKED);

// How many more answers until the results, and how many of those must be games really played.
export function stillNeeded(answers, enough) {
  const played = Math.max(0, PLAYED - heard(answers).filter((a) => !a.want).length);
  return { answers: Math.max(enough - answers.length, played, 0), played };
}

const VIEWS = { int8: Int8Array, uint8: Uint8Array, int16: Int16Array, float32: Float32Array };
const chance = (x) => 1 / (1 + Math.exp(-x));
const logOdds = (p) => Math.log(p / (1 - p));

// Repeatable random numbers from a bell curve, so that each dot stays "the same version of you" as the cloud moves.
export function sameDice(versions, seed, size = 128) {
  let s = seed >>> 0;
  const random = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return Array.from({ length: versions }, () =>
    Float32Array.from({ length: size }, () => Math.sqrt(-2 * Math.log(random() + 1e-12)) * Math.cos(2 * Math.PI * random())));
}

// out = rows x input + bias, for a table stored row after row
function layer(table, bias, input) {
  const out = new Float32Array(bias.length), width = input.length;
  for (let r = 0; r < out.length; r++) {
    let sum = bias[r];
    for (let c = 0, at = r * width; c < width; c++, at++) sum += table[at] * input[c];
    out[r] = sum;
  }
  return out;
}

export class MindReader {
  constructor(about, buffer) {
    this.games = about.games;
    this.about = about;
    this.hiddenGames = new Set(about.hidden);
    this.series = about.games.map(seriesOf);
    for (const [name, { type, shape, start }] of Object.entries(about.arrays)) {
      this[name] = new VIEWS[type](buffer, start, shape.reduce((a, b) => a * b, 1));
    }
    this.hidden = this.inputBias.length;
    this.size = this.toCloudBias.length / 2;
    this.place = new Map([...this.askable].map((g, b) => [g, b]));
  }

  // Where the player probably is (centre) and how unsure the VAE is about it (width).
  cloud(all, never = []) {
    const answers = heard(all), no = [...all.filter((a) => a.kind === AVOIDED).map((a) => a.game), ...never];
    const n = answers.length, sum = new Float32Array(this.hidden);
    for (const { game, kind } of answers) {
      const slot = game + this.games.length * (kind === LIKED ? 0 : kind === DISLIKED ? 1 : 2);
      for (let h = 0, at = slot * this.hidden; h < this.hidden; h++, at++) sum[h] += this.inputs[at] * this.inputsScale[slot];
    }
    for (let h = 0; h < this.hidden; h++) sum[h] = Math.tanh(sum[h] / Math.sqrt(n || 1) + this.inputCount[h] * Math.log1p(n) + this.inputBias[h]);
    const out = layer(this.toCloud, this.toCloudBias, sum);
    const centre = out.slice(0, this.size), width = out.slice(this.size).map((v) => Math.exp(v / 2));
    if (n) this.sayNo(centre, no);
    return { centre, width, logWidth: width.reduce((a, w) => a + Math.log(w), 0) / this.size };
  }

  // Move the centre by the learned step of every game the player has not played. A "no" counts more for a game the VAE
  // expected them to play. Only games the page asks about have a learned step.
  sayNo(centre, no) {
    const asked = no.filter((g) => this.place.has(g));
    if (!asked.length) return;
    const play = this.playScores(centre), most = play.reduce((a, b) => Math.max(a, b));
    const total = most + Math.log(play.reduce((s, v) => s + Math.exp(v - most), 0)), [start, slope] = this.noSurprise;
    const share = Math.min(1, MOST_NO / asked.length);
    for (const g of asked) {
      const b = this.place.get(g), weight = share * 2 * chance(start + slope * (play[g] - total - this.noTypical[b]));
      for (let i = 0; i < this.size; i++) centre[i] += weight * this.noStep[b * this.size + i];
    }
  }

  version(cloud, dice) {
    return cloud.centre.map((c, i) => c + cloud.width[i] * dice[i]);
  }

  flatten(spot) {
    let x = -this.flatMiddle[0], y = -this.flatMiddle[1];
    for (let i = 0; i < this.size; i++) (x += this.flat[i] * spot[i]), (y += this.flat[this.size + i] * spot[i]);
    return [x, y];
  }

  // One row of the last layer: part 0 = play, 1 = thumbs down, 2 = played a lot if disliked
  row(part, game, h) {
    const r = part * this.games.length + game;
    let sum = 0;
    for (let i = 0, at = r * this.hidden; i < this.hidden; i++, at++) sum += this.outputs[at] * h[i];
    return sum * this.outputsScale[r] + this.outputsBias[r];
  }

  inside(spot) {
    return layer(this.fromCloud, this.fromCloudBias, spot).map(Math.tanh);
  }

  playScores(spot) {
    const h = this.inside(spot), out = new Float32Array(this.games.length);
    for (let g = 0; g < out.length; g++) out[g] = this.row(0, g, h);
    return out;
  }

  guess(spot, answers) {
    const rated = thumbs(answers), base = this.about.baseRate, prior = this.about.playerPrior;
    const critical = (rated.filter((a) => a.kind === DISLIKED).length + prior * base) / (rated.length + prior);
    const player = logOdds(critical) - logOdds(base), h = this.inside(spot), n = this.games.length;
    const play = new Float32Array(n), dislike = new Float32Array(n), hate = new Float32Array(n);
    for (let g = 0; g < n; g++) {
      play[g] = this.row(0, g, h);
      dislike[g] = chance(this.row(1, g, h) + this.gameLogit[g] + player);
      hate[g] = dislike[g] * chance(this.row(2, g, h) + this.aLotLogit[g]);
    }
    return { play, dislike, hate };
  }

  // How many of the same players two games share, from 0 to 1. b is a place in the list of askable games.
  closeness(a, b) {
    return (this.similar[a * this.askable.length + b] / 255) ** 2;
  }

  best(taken, score) {
    let best = -1, top = -Infinity;
    for (let b = 0; b < this.askable.length; b++) {
      if (taken.has(this.askable[b])) continue;
      const s = score(b);
      if (s > top) (top = s), (best = this.askable[b]);
    }
    return best;
  }

  closest(game, taken) {
    return this.best(taken, (b) => this.closeness(game, b));
  }

  mostFamous(taken) {
    return this.best(taken, (b) => this.askableFame[b]);
  }

  // How far down the list of famous games we may go. It starts near the top, every real answer makes it a bit more
  // adventurous, and every "never played it" brings it back towards the games everybody knows.
  reach(answers, never, taken) {
    let reach = Math.min(this.askable.length, Math.max(40, 100 + 20 * answers.length - 30 * never.length));
    const left = () => this.askable.subarray(0, reach).reduce((n, g) => n + !taken.has(g), 0);
    while (reach < this.askable.length && left() < 15) reach += 10;
    return reach;
  }

  // Hayk's rule: close to the last game after a like, a jump away from disliked games after a dislike.
  // After "I don't want to", a small step: back to the liked games, but not right beside the rejected one.
  // Every third "never played it" in a row, fall back to the most famous game left.
  nextQuestion(answers, never, neverInARow) {
    const taken = new Set([...answers.map((a) => a.game), ...never]), last = answers.at(-1);
    const told = new Set([...taken].map((g) => this.series[g]));   // one game per series, or it asks about four Batmans
    for (const g of this.askable) if (told.has(this.series[g])) taken.add(g);
    if (!last || neverInARow % 3 === 2) return this.mostFamous(taken);
    for (const g of this.askable.subarray(this.reach(answers, never, taken))) taken.add(g);
    if (last.kind !== DISLIKED && last.kind !== AVOIDED) return this.closest(last.game, taken);
    const liked = heard(answers).filter((a) => a.kind !== DISLIKED), stay = last.kind === AVOIDED ? 0.7 : 0.3;
    const away = last.kind === AVOIDED ? [last] : answers.filter((a) => a.kind === DISLIKED);
    const left = [...this.askable.keys()].filter((b) => !taken.has(this.askable[b]));
    const rank = (value) => new Map([...left].sort((a, b) => value(a) - value(b)).map((b, i) => [b, (i + 1) / left.length]));
    const fit = rank(liked.length ? (b) => liked.reduce((s, a) => s + this.closeness(a.game, b), 0) : (b) => this.askableFame[b]);
    const near = rank((b) => Math.max(...away.map((a) => this.closeness(a.game, b))));
    return this.best(taken, (b) => stay * fit.get(b) - (1 - stay) * near.get(b));
  }

  // The hate-play chance, corrected for promising too much on its strongest warnings.
  honest(promised) {
    const x = this.correctX, y = this.correctY;
    if (promised <= x[0]) return y[0];
    for (let i = 1; i < x.length; i++) if (promised <= x[i]) return y[i - 1] + ((y[i] - y[i - 1]) * (promised - x[i - 1])) / (x[i] - x[i - 1]);
    return y[y.length - 1];
  }

  results(answers, never, dice, warned = []) {
    const known = new Set([...answers.map((a) => a.game), ...this.hiddenGames]), cloud = this.cloud(answers, never);
    const { play, dislike, hate } = this.guess(cloud.centre, answers);

    const votes = new Uint16Array(this.games.length);
    for (const d of dice) for (const g of topGames(this.playScores(this.version(cloud, d)), 20, known)) votes[g]++;
    const wanted = [...votes.keys()].filter((g) => votes[g] > 0).sort((a, b) => votes[b] - votes[a] || play[b] - play[a]);
    const enjoyed = wanted.filter((g) => dislike[g] < 0.25);
    const suggestions = [...enjoyed, ...wanted.filter((g) => dislike[g] >= 0.25).sort((a, b) => dislike[a] - dislike[b])].slice(0, 5);

    const listed = (some) => some.map(({ game }) => ({ game, enjoy: 1 - dislike[game] })).sort((a, b) => b.enjoy - a.enjoy);
    const wants = listed(answers.filter((a) => a.want)), avoided = listed(answers.filter((a) => a.kind === AVOIDED));

    // Only warn about games this player might really try, and that are clearly riskier for them than for most.
    let warning = null;
    for (const game of topGames(play, 400, new Set([...known, ...warned]))) {
      const risk = this.honest(hate[game]), times = risk / this.hateRate[game];
      if (times >= 1.5 && (!warning || risk > warning.risk)) warning = { game, risk, times };
    }

    const rated = thumbs(answers), most = Math.sqrt(this.pickiness.length) - 1, n = Math.min(rated.length, most);
    const down = Math.round((rated.filter((a) => a.kind === DISLIKED).length * n) / (rated.length || 1));
    return { play: suggestions.map((game) => ({ game, votes: votes[game], enjoy: 1 - dislike[game] })), wants, avoided, warning, pickier: n ? this.pickiness[n * (most + 1) + down] : 0.5 };
  }
}

// "Batman: Arkham City" and "Batman: Arkham Knight" are one series, and so are "DARK SOULS II" and "DARK SOULS III".
export function seriesOf(title) {
  const words = title.toLowerCase().replace(/[™®©’'’]/g, "").replace(/^(rise|shadow) of the (?=tomb raider)/, "").split(/[^\p{L}\p{N}]+/u).filter((w) => w && !["the", "a", "of", "tom", "clancys", "sid", "meiers"].includes(w));
  const first = words[0] ?? title;
  return first.length >= 5 || words.length < 2 ? first : `${first} ${words[1]}`;
}

export function topGames(scores, count, without) {
  return [...scores.keys()].filter((g) => !without.has(g)).sort((a, b) => scores[b] - scores[a]).slice(0, count);
}
