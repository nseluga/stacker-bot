// The wait for the 3D code, with chest3d.js stood in for by a module that arrives when the test says.
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

const stub = "data:text/javascript," + encodeURIComponent("await globalThis.__arrive; export const mount = (b, t) => globalThis.__mount(b, t);");
register("data:text/javascript," + encodeURIComponent(
  `export const resolve = (s, c, next) => (s === "./chest3d.js" ? { url: ${JSON.stringify(stub)}, shortCircuit: true } : next(s, c));`));

// catches: a crate that swaps flat -> 3D after giving up, or 3D mounted onto a crate already opened or closed.
test("client: 3D code that arrives late mounts only on a crate still waiting on screen", async (t) => {
  let arrive;
  globalThis.__arrive = new Promise((ok) => (arrive = ok));
  const mounted = [];
  globalThis.__mount = (b) => (mounted.push(b.id), b.classList.add("in3d"), () => mounted.push("open:" + b.id));
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { loadCrate, openCrate, showCrate } = await import("../client/crate3d.js");
  const box = (id) => {
    const c = new Set(), b = { id, innerHTML: "", isConnected: true, hidden: false, closest: () => (b.hidden ? b : null) };
    b.classList = { add: (...k) => k.forEach((x) => c.add(x)), remove: (...k) => k.forEach((x) => c.delete(x)), contains: (k) => c.has(k) };
    return b;
  };
  const waiting = (b) => b.classList.contains("wait3d");

  const slow = box("slow");
  showCrate(slow, "epic");
  t.mock.timers.tick(3999);
  assert.ok(waiting(slow), "still empty just under the limit");
  t.mock.timers.tick(1);
  assert.ok(!waiting(slow), "the flat crate at the limit");

  const opened = box("opened"), closed = box("closed"), gone = box("gone"), inTime = box("inTime");
  for (const b of [opened, closed, gone, inTime]) showCrate(b, "epic");
  openCrate(opened, "epic");
  assert.ok(!waiting(opened) && opened.classList.contains("burst"));
  closed.hidden = true;
  gone.isConnected = false;
  arrive();
  await loadCrate();
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(mounted, ["inTime"], "not the timed out, opened, closed or removed ones");
  assert.ok(![opened, closed, gone, inTime].some(waiting), "nothing left invisible");

  const next = box("next");
  showCrate(next, "legendary");
  assert.deepEqual(mounted, ["inTime", "next"], "loaded: mounted before showCrate returns, so before any paint");
  openCrate(next, "legendary");
  assert.equal(mounted.at(-1), "open:next", "the 3D lid opens, not the flat drawing");
  t.mock.timers.tick(4000);
  assert.ok(next.classList.contains("in3d"));
});
