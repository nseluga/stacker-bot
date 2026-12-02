// A stand-in for web/net/net_bot.py in the server tests (stage plan `dashboard`, piece 5). It speaks
// the same protocol, one JSON line in and one out, but always picks the LAST legal action. The
// server's fallback plays the FIRST, so a test can tell a real reply from a fallback.
//   --die-after N   exit after N replies (a sidecar crashing mid-hand)
//   --error-on N    answer request number N (counting from 0) with {id, error}
// Like net_bot.py, it reads each history entry's action, and answers a request whose history has an
// entry without one with an error, so a server test catches a history sent in the wrong shape.
// Lives outside test/, where node --test would run it as a test file.
// Run: node fixtures/fake_sidecar.js [--die-after N] [--error-on N]

import { createInterface } from "node:readline";

// Flag values from the command line; null when the flag is absent.
function flag(flagName) {
  const at = process.argv.indexOf(flagName);
  if (at === -1) {
    return null;
  }
  return Number(process.argv[at + 1]);
}

const dieAfter = flag("--die-after");
const errorOn = flag("--error-on");

let requests = 0;
createInterface({ input: process.stdin }).on("line", (line) => {
  const request = JSON.parse(line);
  let historyReadable = true;
  for (const entry of request.observation.history) {
    if (entry.action === undefined) {
      historyReadable = false;
    }
  }
  if (requests === errorOn) {
    process.stdout.write(JSON.stringify({ id: request.id, error: "planted error" }) + "\n");
  } else if (!historyReadable) {
    process.stdout.write(JSON.stringify({ id: request.id, error: "history entry without an action" }) + "\n");
  } else {
    // A rank request also gets a Q per row: the row number, so the last action ranks first.
    const q = request.rank ? { q: request.actions.map((_, i) => i) } : {};
    process.stdout.write(JSON.stringify({ id: request.id, index: request.actions.length - 1, ...q }) + "\n");
  }
  requests += 1;
  if (requests === dieAfter) {
    process.exit(1);
  }
});
