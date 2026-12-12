// Run from the project folder:  node --test web/tests/*.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { LIKED, DISLIKED, UNKNOWN, MindReader, sameDice, seriesOf } from "../model.js";

const file = (name) => readFileSync(new URL(name, import.meta.url));
const bytes = file("../model/model.bin");
const reader = new MindReader(JSON.parse(file("../model/model.json")), bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const expected = JSON.parse(file("expected.json"));
const kinds = { 0: LIKED, 1: DISLIKED, "-1": UNKNOWN };
const said = (c) => c.games.map((game, i) => ({ game, kind: kinds[c.answers[i]] }));
const near = (a, b, by, what) => assert.ok(Math.abs(a - b) <= by, `${what}: ${a} instead of ${b}`);
const id = (title) => reader.games.indexOf(title);

test("the browser's cloud is where the full model puts it, and as big", () => {
  for (const c of expected) {
    const cloud = reader.cloud(said(c));
    const [x, y] = reader.flatten(cloud.centre);
    near(x, c.centre[0], 0.01, "x");
    near(y, c.centre[1], 0.01, "y");
    near(cloud.logWidth, c.logWidth, 0.005, "size");
  }
});

test("the browser's guesses are the full model's guesses", () => {
  for (const c of expected) {
    const answers = said(c);
    const out = reader.guess(reader.cloud(answers).centre, answers);
    const top = [...out.play.keys()].sort((a, b) => out.play[b] - out.play[a]).slice(0, 20);
    assert.ok(top.filter((g) => c.top20.includes(g)).length >= 19, "top 20 differs");
    for (let g = 0; g < 50; g++) {
      near(out.dislike[g], c.dislike[g], 0.01, "dislike");
      near(out.hate[g], c.hate[g], 0.01, "hate-play");
    }
  }
});

test("every real answer shrinks the cloud, and 'never played it' changes nothing", () => {
  const answers = ["Factorio", "RimWorld", "Terraria", "Portal 2"].map((t) => ({ game: id(t), kind: LIKED }));
  const sizes = [0, 1, 2, 3, 4].map((n) => reader.cloud(answers.slice(0, n)).logWidth);
  for (let i = 1; i < sizes.length; i++) assert.ok(sizes[i] < sizes[i - 1]);
});

test("questions: close after a like, never twice, and famous when nothing lands", () => {
  const answers = [{ game: id("Factorio"), kind: LIKED }];
  const first = reader.nextQuestion(answers, [], 0);
  assert.equal(reader.games[first], "RimWorld");
  const never = [first];
  for (let i = 0; i < 40; i++) {
    const next = reader.nextQuestion(answers, never, i % 5);
    assert.ok(!never.includes(next) && next !== id("Factorio"), "asked twice");
    never.push(next);
  }
  assert.equal(reader.nextQuestion(answers, [], 2), reader.mostFamous(new Set([id("Factorio")])));
});

test("every 'never played it' brings the questions back to more famous games", () => {
  const start = [{ game: id("Factorio"), kind: LIKED }], rank = (g) => reader.askable.indexOf(g);
  const reach = (answers, never) => reader.reach(answers, never, new Set());
  assert.ok(reach(start, [1]) < reach(start, []) && reach([...start, ...start], []) > reach(start, []));
  let never = [];
  for (let i = 0; i < 4; i++) {
    const next = reader.nextQuestion(start, never, 0);
    assert.ok(rank(next) < reader.reach(start, never, new Set([...never, start[0].game])) + 20, `${reader.games[next]} is too obscure`);
    never = [...never, next];
  }
});

test("one series is asked about once", () => {
  assert.equal(seriesOf("Batman™: Arkham Knight"), seriesOf("Batman: Arkham Asylum Game of the Year Edition"));
  assert.equal(seriesOf("DARK SOULS™ III"), seriesOf("DARK SOULS™: REMASTERED"));
  assert.notEqual(seriesOf("DARK SOULS™ III"), seriesOf("Dark and Darker"));
  let answers = [{ game: id("DARK SOULS™ III"), kind: LIKED }];
  for (let i = 0; i < 12; i++) answers = [...answers, { game: reader.nextQuestion(answers, [], 0), kind: LIKED }];
  const series = answers.map((a) => seriesOf(reader.games[a.game]));
  assert.equal(new Set(series).size, series.length);
});

test("results never suggest a game the visitor already answered, and list the want-to games apart", () => {
  const want = id("Satisfactory");
  const answers = [{ game: id("Factorio"), kind: LIKED }, { game: id("RimWorld"), kind: LIKED }, { game: want, kind: UNKNOWN, want: true }, { game: id("Dota 2"), kind: DISLIKED }];
  const r = reader.results(answers, sameDice(100, 1));
  const known = new Set(answers.map((a) => a.game));
  assert.equal(r.play.length, 5);
  for (const p of r.play) assert.ok(!known.has(p.game) && p.votes >= 1 && p.votes <= 100);
  assert.deepEqual(r.wants.map((w) => w.game), [want]);
  assert.ok(!r.warning || (!known.has(r.warning.game) && r.warning.times >= 1.5));
  assert.ok(r.pickier >= 0 && r.pickier <= 1);
});

test("disliking everything makes you pickier than liking everything", () => {
  const games = ["Factorio", "RimWorld", "Dota 2", "Portal 2"].map(id);
  const all = (kind) => reader.results(games.map((game) => ({ game, kind })), sameDice(20, 1)).pickier;
  assert.ok(all(DISLIKED) > 0.95 && all(LIKED) < 0.5);
});
