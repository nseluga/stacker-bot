// client/patch.js: a redraw leaves the page holding exactly the new HTML while everything that stayed keeps its element,
// and a running animation is only started over when it is a new one. Drawn on a small stand-in for the browser's DOM.
import assert from "node:assert/strict";
import { test } from "node:test";

class Node {
  constructor(name, type = 1) { Object.assign(this, { nodeName: name, nodeType: type, childNodes: [], attrs: new Map(), nodeValue: null, parent: null, value: "", checked: false }); }
  get className() { return this.attrs.get("class") ?? ""; }
  get id() { return this.attrs.get("id") ?? ""; }
  get type() { return this.attrs.get("type") ?? "text"; }
  get dataset() { return Object.fromEntries([...this.attrs].filter(([k]) => k.startsWith("data-")).map(([k, v]) => [k.slice(5), v])); }
  get attributes() { return [...this.attrs].map(([name, value]) => ({ name, value })); }
  get firstChild() { return this.childNodes[0] ?? null; }
  get nextSibling() { const c = this.parent.childNodes; return c[c.indexOf(this) + 1] ?? null; }
  get textContent() { return this.nodeType === 3 ? this.nodeValue : this.childNodes.map((c) => c.textContent).join(""); }
  getAttribute(k) { return this.attrs.get(k) ?? null; }
  hasAttribute(k) { return this.attrs.has(k); }
  setAttribute(k, v) { this.attrs.set(k, v); }
  removeAttribute(k) { this.attrs.delete(k); }
  remove() { if (this.parent) this.parent.childNodes.splice(this.parent.childNodes.indexOf(this), 1); this.parent = null; }
  insertBefore(n, at) { n.remove(); this.childNodes.splice(at ? this.childNodes.indexOf(at) : this.childNodes.length, 0, n); n.parent = this; return n; }
  querySelectorAll() { return this.childNodes.flatMap((c) => [...(c.attrs.has("style") ? [c] : []), ...c.querySelectorAll()]); }
  isEqualNode(o) { return html(this) === html(o); }
  getAnimations() { return (this.runs ??= [{ animationName: "x", currentTime: 900, playState: "running" }]); }
  get classList() { return { add: (c) => this.attrs.set("class", `${this.className} ${c}`) }; }
  addEventListener(type, fn) { this[`on${type}`] = fn; }
  get content() { return this; }
  set innerHTML(src) {
    this.childNodes.length = 0;
    let at = this;
    for (const [, close, tag, attrs, text] of src.matchAll(/<(\/?)(\w+)([^>]*)>|([^<]+)/g)) {
      if (text) { const t = new Node("#text", 3); t.nodeValue = text; at.insertBefore(t, null); continue; }
      if (close) { at = at.parent; continue; }
      const n = new Node(tag === "svg" ? tag : tag.toUpperCase());
      for (const [, k, v] of attrs.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) n.attrs.set(k, v ?? "");
      n.value = n.attrs.get("value") ?? ""; n.checked = n.attrs.has("checked");
      at.insertBefore(n, null);
      if (tag !== "input") at = n;
    }
  }
}
const html = (n) => (n.nodeType === 3 ? n.nodeValue : `<${n.nodeName} ${[...n.attrs].sort().map((a) => a.join("=")).join(" ")}>${n.childNodes.map(html).join("")}</>`);
const inner = (n) => n.childNodes.map(html).join("");
const parse = (src) => { const n = new Node("T"); n.innerHTML = src; return n; };
let clock = 0, screens = 0;
globalThis.document = { createElement: () => new Node("TEMPLATE"), activeElement: null };
const { paint } = await import("../client/patch.js");
performance.now = () => clock;

const fresh = (src) => { const el = new Node("DIV"), key = `s${screens++}`; paint(el, src, key); return [el, (next) => paint(el, next, key)]; };

test("a redraw leaves exactly the new HTML and keeps the elements that stayed", () => {
  const [el, draw] = fresh(`<b class="x">one</b><p id="a">A</p><p id="b" title="t">B</p><i data-card="3"></i>`);
  const [, a, b, card] = el.childNodes;
  const next = `<i data-card="3" class="up"></i><p id="b">B2<u>new</u></p><p id="c">C</p>`;
  draw(next);
  assert.equal(inner(el), inner(parse(next)));
  assert.equal(el.childNodes[0], card);
  assert.equal(el.childNodes[1], b);
  assert.equal(a.parent, null);
  // what a script did to an element that stayed is undone, as it was when every element was new
  b.setAttribute("style", "translate: 4px"); b.setAttribute("class", "dragged");
  draw(next);
  assert.equal(inner(el), inner(parse(next)));
});

test("another screen, or null, is built fresh", () => {
  const [el, draw] = fresh(`<p id="a">A</p>`), a = el.childNodes[0];
  draw(`<p id="a">A</p>`);
  assert.equal(el.childNodes[0], a);
  paint(el, `<p id="a">A</p>`, null);
  assert.notEqual(el.childNodes[0], a);
});

test("a clock for the same run is left alone; a new run starts the animation over", () => {
  clock = 1000;
  const pod = (fel, left = 10, more = "") => `<div class="pod" data-seat="1" style="left:${left}%;--ph:-${clock % 3200}ms;--fel:-${fel}ms${more}"><i></i></div>`;
  const [el, draw] = fresh(pod(0)), p = el.childNodes[0];
  clock = 1400;
  draw(pod(400)); // 400 ms in: the same shake
  assert.match(p.getAttribute("style"), /--fel:-0ms/);
  assert.equal(p.getAnimations()[0].currentTime, 900);
  draw(pod(400, 20)); // it also moved: the place is new, the clock is not
  assert.match(p.getAttribute("style"), /left:20%.*--fel:-0ms/);
  assert.equal(p.getAnimations()[0].currentTime, 900);
  clock = 3000;
  draw(pod(5, 20)); // a second shake, begun just now
  assert.equal(el.childNodes[0], p);
  assert.match(p.getAttribute("style"), /--fel:-5ms/);
  assert.equal(p.getAnimations()[0].currentTime, 0);
  p.getAnimations()[0].currentTime = 900;
  clock = 3100;
  draw(pod(105, 20, ";--tel:-0ms")); // an emote on top of it
  assert.equal(p.getAnimations()[0].currentTime, 0);
});

test("the turn clock counts down to one end: only a new end restarts it", () => {
  clock = 0;
  const bar = (left) => `<u class="bar" style="--l0:${left / 30000};--rem:${left}ms"></u>`;
  const [el, draw] = fresh(bar(30000)), u = el.childNodes[0];
  clock = 5000;
  draw(bar(25000));
  assert.equal(u.getAnimations()[0].currentTime, 900);
  draw(bar(30000)); // your next turn
  assert.equal(u.getAnimations()[0].currentTime, 0);
});

test("an element added while its parent's animation runs gets today's clock, not the parent's old one", () => {
  clock = 0;
  const [el, draw] = fresh(`<div class="hand" style="--el:0ms"><i data-card="1"></i></div>`);
  clock = 600;
  draw(`<div class="hand" style="--el:600ms"><i data-card="1"></i><i data-card="2"></i></div>`);
  const [one, two] = el.childNodes[0].childNodes;
  assert.equal(one.getAttribute("style"), null);
  assert.match(two.getAttribute("style"), /--el:600ms/);
  clock = 900;
  draw(`<div class="hand" style="--el:900ms"><i data-card="1"></i><i data-card="2"></i></div>`); // and keeps it: losing it would jump
  assert.match(two.getAttribute("style"), /--el:600ms/);
});

// catches: the parent's clock run into the element's own first style ("--tel:902ms--dx:4px"), which loses both.
test("a clock handed to an added element is a style of its own", () => {
  const [el, draw] = fresh(`<div class="pile" style="--tel:10ms"></div>`);
  clock += 50;
  draw(`<div class="pile" style="--tel:60ms"><p style="--dx:4px"></p></div>`);
  assert.equal(el.childNodes[0].childNodes[0].getAttribute("style"), "--tel:60ms;--dx:4px");
});

test("a data-out element stays, out of the way, until it has animated out", () => {
  const sheet = `<div class="wrap" data-out><b>s</b></div>`, [el, draw] = fresh(`<p id="a">A</p>${sheet}<p id="b">B</p>`), [a, old, b] = el.childNodes;
  draw(`<p id="a">A</p><p id="b">B</p>`);
  assert.equal(old.className, "wrap out");
  assert.deepEqual(el.childNodes, [a, old, b]);
  draw(`<p id="a">A2</p>${sheet}<p id="b">B</p>`); // opened again before it had gone: a new one
  const again = el.childNodes.find((n) => n.className === "wrap");
  assert.ok(again && again !== old);
  old.onanimationend({ target: old });
  assert.deepEqual(el.childNodes, [a, again, b]);
  again.runs = []; // motion is off: gone at once
  draw(`<p id="a">A2</p><p id="b">B</p>`);
  assert.deepEqual(el.childNodes, [a, b]);
});

test('data-out="fade" fades away where it is, and only then goes', async () => {
  const [el, draw] = fresh(`<div class="pile"><i class="play" data-out="fade"></i></div>`), pile = el.childNodes[0], card = pile.childNodes[0];
  let faded, to;
  card.animate = (k) => { to = k; return { finished: new Promise((done) => (faded = done)) }; };
  draw(`<div class="pile"></div>`);
  assert.deepEqual(pile.childNodes, [card]);
  assert.deepEqual(to, { opacity: 0 });
  faded(); await Promise.resolve(); await Promise.resolve();
  assert.deepEqual(pile.childNodes, []);
});

test("the field being typed in keeps its text; other fields and ticks take the new HTML's", () => {
  const src = `<input id="a" value="x"><input id="b" value="x"><input id="t" type="checkbox" checked>`;
  const [el, draw] = fresh(src), [a, b, t] = el.childNodes;
  a.value = "typing"; b.value = "left"; t.checked = false;
  document.activeElement = a;
  draw(src);
  document.activeElement = null;
  assert.deepEqual([a.value, b.value, t.checked], ["typing", "x", true]);
});

test("a mounted review keeps what it drew; an opened details stays open", () => {
  const src = `<div id="review"></div><details><summary>s</summary></details>`;
  const [el, draw] = fresh(src), [review, more] = el.childNodes;
  review.reviewKey = "hand 1"; review.innerHTML = "<b>move 6</b>";
  more.setAttribute("open", "");
  draw(src);
  assert.equal(review.textContent, "move 6");
  assert.ok(more.hasAttribute("open"));
});
