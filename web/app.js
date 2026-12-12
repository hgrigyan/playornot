import { CloudView } from "./cloud.js";
import { AVOIDED, DISLIKED, LIKED, UNKNOWN, MindReader, sameDice, stillNeeded } from "./model.js";

const ENOUGH = 8, LOST = 5;    // real answers until the results, and "never"s until the joke
const $ = (id) => document.getElementById(id);
const stage = $("stage"), input = $("title"), matches = $("matches"), main = document.querySelector("main"), label = document.querySelector("label");
const dice = sameDice(100, 7);
const clean = (title) => title.replace(/[™®©]/g, "").replace(/\s+/g, " ").trim();
const simple = (text) => clean(text).toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[^\p{L}\p{N}]+/gu, " ").trim();

const ANSWERS = [
  { text: "Liked it", kind: LIKED },
  { text: "Didn’t like it", kind: DISLIKED },
  { text: "Played it, no opinion", kind: UNKNOWN },
  { text: "Haven’t, but I want to", kind: UNKNOWN, want: true },
  { text: "Haven’t, and I don’t want to", kind: AVOIDED },
];
const JOKES = [
  ["Five games, five times never.", "Are you sure you’re in the right place? The knitting page is two doors down."],
  ["Never, never, never, never, never.", "I was trained on 493,496 players for this. Chess is nice too, I hear."],
  ["Another five you’ve never played.", "At this point I’m learning more about the crowd than about you."],
];

let reader, view, names;
let answers = [], never = [], inARow = 0, jokes = 0, asking = null, typed = false, next = ENOUGH, history = [];

const make = (tag, props = {}, ...children) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
};
const button = (text, onclick) => make("button", { type: "button", textContent: text, onclick });
const name = (game) => clean(reader.games[game]);

// Fade the old question out and the new one in. If another change comes meanwhile, only the last one is shown.
const calm = matchMedia("(prefers-reduced-motion: reduce)");
let turn = 0;

async function show(...nodes) {
  const mine = ++turn;
  if (!calm.matches && stage.childElementCount) {
    stage.inert = true;
    await stage.animate([{ opacity: 1, transform: "none" }, { opacity: 0, transform: "translateY(-8px)" }], { duration: 170, easing: "ease-in", fill: "forwards" }).finished;
    if (mine !== turn) return;
  }
  stage.getAnimations().forEach((a) => a.cancel());
  stage.inert = false;
  stage.replaceChildren(...nodes);
  if (calm.matches) return;
  // the question first, then its answers
  [...stage.children].forEach((part, i) => part.animate([{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }],
    { duration: 380, delay: i * 90, easing: "cubic-bezier(.2,.7,.2,1)", fill: "backwards" }));
}

function saveForUndo() {
  history.push({ answers, never, inARow, jokes, asking, typed, next });
}

function undo() {
  ({ answers, never, inARow, jokes, asking, typed, next } = history.pop());
  redraw();
  ask();
}

// The heart races while the VAE is unsure, and calms down as the cloud shrinks.
function redraw() {
  const cloud = reader.cloud(answers);
  const spots = dice.map((d) => reader.flatten(reader.version(cloud, d)));
  const [mx, my] = reader.flatten(cloud.centre);
  const radius = Math.sqrt(spots.reduce((s, [x, y]) => s + (x - mx) ** 2 + (y - my) ** 2, 0) / spots.length / 2);
  const unsure = Math.min(1, Math.max(0, (radius - 0.36) / 0.42));
  view.show(spots, 46 + 46 * unsure);
}

function answer(choice) {
  if (stage.inert) return;   // the next question is still fading in
  saveForUndo();
  const game = asking;
  if (choice) {
    answers = [...answers, { game, kind: choice.kind, want: choice.want }];
    never = never.filter((g) => g !== game);   // typed in after all
    inARow = 0;
    if (choice.kind !== AVOIDED) {   // only show numbers running through the model when they do
      const layers = document.querySelector(".layers");
      layers.classList.remove("through");
      void layers.offsetWidth;   // restart the animation
      layers.classList.add("through");
    }
    redraw();
  } else {
    never = [...never, game];
    inARow++;
  }
  asking = null;
  typed = false;
  if (choice && !stillNeeded(answers, next).answers) return showResults();
  if (inARow > 0 && inARow % LOST === 0) return joke();
  ask();
}

function ask() {
  main.classList.remove("done");
  if (!answers.length && asking === null) return show();
  if (asking === null) asking = reader.nextQuestion(answers, never, inARow);
  if (asking < 0) return showResults();   // every famous game has been asked about
  label.textContent = answers.length ? "Or name another game you’ve played" : "Name a game you’ve played";
  const choices = make("div", { className: "answers" }, ...ANSWERS.map((a) => button(a.text, () => answer(a))));
  if (!typed) choices.append(button("Never played it", () => answer(null)));
  return show(make("h2", { textContent: typed ? `${name(asking)}. And?` : `Have you played ${name(asking)}?` }), choices, controls());
}

function controls() {
  const { answers: left, played } = stillNeeded(answers, next);
  const many = left === 1 ? "One" : left, s = left === 1 ? "" : "s";
  const todo = played === left ? `I need ${many.toString().toLowerCase()} more game${s} you’ve played` : `${many} more answer${s} to go`;
  const row = make("div", { className: "after" });
  if (answers.length) row.append(make("span", { textContent: todo, style: "align-self:center" }));
  if (!played) row.append(button("Show me now", showResults));
  if (history.length) row.append(button("Undo", undo));
  return row;
}

function joke() {
  const [title, line] = JOKES[jokes++ % JOKES.length];
  const keep = button("No, ask me more", ask);
  show(make("h2", { textContent: title }), make("p", { textContent: line, style: "margin-top:.4rem" }),
    make("div", { className: "answers" }, button("Fine, I’ll name one myself", () => input.focus()), keep));
}

const people = (share) => `${Math.min(99, Math.max(1, Math.round(100 * share)))}%`;   // nothing is ever certain

function showResults() {
  const r = reader.results(answers, dice);
  main.classList.add("done");
  label.textContent = "Add another game you’ve played";

  const play = make("ol", { className: "play" }, ...r.play.map((p) => make("li", {},
    make("span", { className: "votes", textContent: p.votes }),
    make("span", {}, make("b", { textContent: name(p.game) }), make("small", { textContent: `${people(p.enjoy)} chance you’d like it` })))));
  const side = make("div", { className: "side" });
  if (r.wants.length) side.append(wantList(r.wants));
  if (r.avoided.length) side.append(avoidList(r.avoided));
  side.append(warning(r, []), make("section", {}, make("h2", { textContent: "How hard are you to please?" }), make("p", { textContent: picky(r.pickier) })));

  const shown = show(
    make("div", { className: "results" },
      make("section", {}, make("h2", { textContent: "You’d play these, and like them" }), play,
        make("p", { className: "note", textContent: "The number says how many of the 100 versions of you would play it." })),
      side),
    make("div", { className: "after" },
      button("Keep going", () => { next = answers.length + 4; asking = null; ask(); }),
      button("Start over", startOver)));
  shown.then(() => stage.scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "nearest" }));
}

function picky(share) {
  if (!answers.some((a) => a.kind === LIKED || a.kind === DISLIKED)) return "No idea. You haven’t liked or disliked anything yet.";
  if (share >= 0.45 && share <= 0.55) return "Exactly as hard as everyone else.";
  return share > 0.5 ? `You dislike more games than ${people(share)} of players.` : `You’re easier to please than ${people(1 - share)} of players.`;
}

function wantList(wants) {
  const lines = wants.map(({ game, enjoy }, i) => {
    const advice = enjoy < 0.65 ? "maybe skip it" : i === 0 && wants.length > 1 ? "start here" : "go for it";
    return make("li", {}, make("b", { textContent: name(game) }), `: ${people(enjoy)} chance you’d like it, ${advice}`);
  });
  return make("section", { className: "wants" }, make("h2", { textContent: "The games you want to play" }), make("ol", {}, ...lines));
}

// These numbers come from people who chose to play the game, so don't call them the visitor's own chance.
function avoidList(avoided) {
  const lines = avoided.slice(0, 3).map(({ game, enjoy }) => {
    const verdict = enjoy < 0.65 ? "You’re probably right." : enjoy < 0.85 ? "Hard to say." : "Sure about that?";
    return make("li", {}, make("b", { textContent: name(game) }), `: about ${people(enjoy)} of players like you who tried it liked it. ${verdict}`);
  });
  return make("section", { className: "wants" }, make("h2", { textContent: "The games you don’t want to play" }), make("ol", {}, ...lines));
}

// Hate-play: its own little game, with the score kept in this browser.
function warning(r, warned) {
  const box = make("section", { className: "warning" }), score = JSON.parse(localStorage.getItem("hate-play") || "[0,0]");
  const show = (w) => {
    if (!w) return box.replaceChildren(make("h2", { textContent: "Hate-play warning" }), make("p", { textContent: warned.length ? "That’s all I have for you. No more warnings." : "Nothing stands out. You seem safe." }));
    const said = (right) => {
      if (right !== null) {
        score[0] += right ? 1 : 0;
        score[1] += 1;
        localStorage.setItem("hate-play", JSON.stringify(score));
      }
      warned.push(w.game);
      if (right === null) return show(reader.results(answers, [], warned).warning);
      reply.replaceWith(make("p", { className: "note", textContent: `${right ? "Knew it." : "Good for you."} I’ve been right about you ${score[0]} of ${score[1]} times. In tests, my 2,000 boldest warnings were right 17% of the time.` }));
    };
    const reply = make("div", {}, make("p", { className: "note", textContent: "Was I right?" }),
      make("div", { className: "answers" }, button("Yes, sadly", () => said(true)), button("Played it, but no", () => said(false)), button("Never played it", () => said(null))));
    box.replaceChildren(make("h2", { textContent: "Careful with this one" }), make("strong", { textContent: name(w.game) }),
      make("p", { textContent: `You might sink hours into it and still hate it: ${w.times.toFixed(1)}× more likely than most people who play it.` }), reply);
  };
  show(r.warning);
  return box;
}

function startOver() {
  answers = []; never = []; inARow = 0; asking = null; typed = false; next = ENOUGH; history = [];
  label.textContent = "Name a game you’ve played";
  redraw();
  ask();
  input.focus();
}

// The search box
let found = [], picked = -1;

function search() {
  const wanted = simple(input.value);
  if (!wanted) return close();
  const taken = new Set(answers.map((a) => a.game)), starts = [], has = [];
  for (let g = 0; g < names.length && starts.length < 8; g++) {
    if (taken.has(g)) continue;
    if (names[g].startsWith(wanted)) starts.push(g);
    else if (` ${names[g]}`.includes(` ${wanted}`) && has.length < 8) has.push(g);
  }
  found = [...starts, ...has].slice(0, 8);
  picked = found.length ? 0 : -1;
  matches.replaceChildren(...(found.length ? found.map((g, i) => make("li", { id: `m${i}`, role: "option", textContent: name(g), onmousedown: (e) => (e.preventDefault(), choose(g)) }))
    : [make("li", { className: "none", textContent: "I don’t know that one. I know 5,000 games, up to 2022." })]));
  matches.hidden = false;
  input.setAttribute("aria-expanded", "true");
  mark();
}

function mark() {
  [...matches.children].forEach((li, i) => li.setAttribute("aria-selected", String(i === picked)));
  if (picked >= 0) input.setAttribute("aria-activedescendant", `m${picked}`), matches.children[picked].scrollIntoView({ block: "nearest" });
}

function close() {
  matches.hidden = true;
  input.setAttribute("aria-expanded", "false");
  input.removeAttribute("aria-activedescendant");
}

function choose(game) {
  input.value = "";
  close();
  if (main.classList.contains("done")) next = answers.length + 1;
  asking = game;
  typed = true;
  ask().then(() => stage.querySelector("button")?.focus({ preventScroll: true }));
}

input.addEventListener("input", search);
input.addEventListener("blur", close);
input.addEventListener("keydown", (e) => {
  if (matches.hidden || !found.length) return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    picked = (picked + (e.key === "ArrowDown" ? 1 : -1) + found.length) % found.length;
    mark();
  } else if (e.key === "Escape") close();
});
$("say").addEventListener("submit", (e) => {
  e.preventDefault();
  if (picked >= 0 && !matches.hidden) choose(found[picked]);
});

async function load() {
  const [about, response] = await Promise.all([fetch("model/model.json").then((r) => r.json()), fetch("model/model.bin")]);
  if (!response.ok) throw new Error(`model.bin: ${response.status}`);
  const total = Math.max(...Object.values(about.arrays).map((a) => a.start)) || 1, parts = [];
  let got = 0;
  for (const stream = response.body.getReader(); ; ) {
    const { done, value } = await stream.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    input.placeholder = `Waking up… ${Math.min(99, Math.round((100 * got) / total))}%`;
  }
  reader = new MindReader(about, await new Blob(parts).arrayBuffer());
  names = reader.games.map(simple);
  const crowd = Array.from({ length: reader.crowd.length / 2 }, (_, i) => [reader.crowd[2 * i], reader.crowd[2 * i + 1]]);
  document.querySelector(".count b").textContent = about.learnedNumbers.toLocaleString("en");
  const stranger = dice.map((d) => reader.flatten(reader.version(reader.cloud([]), d)));
  const middle = (axis) => (Math.min(...stranger.map((s) => s[axis])) + Math.max(...stranger.map((s) => s[axis]))) / 2;
  view = new CloudView($("cloud"), crowd, [middle(0), middle(1)]);
  redraw();
  input.disabled = false;
  input.placeholder = "Terraria, Portal 2, Dota 2…";
  if (matchMedia("(pointer: fine)").matches) input.focus();
}

load().catch((error) => {
  console.error(error);
  input.placeholder = "It didn’t load";
  stage.replaceChildren(make("p", { textContent: "The model didn’t load. Check your connection and reload the page." }));
});
