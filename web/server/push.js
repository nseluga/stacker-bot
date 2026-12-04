// Apple push (APNs) for the iOS app, with no dependencies: HTTP/2 to Apple, auth by a token signed with the
// team's .p8 key. Configured by env; without it, makePusher returns null and the server sends no pushes.
//   APNS_KEY_FILE  path to AuthKey_XXXX.p8      APNS_KEY_ID  its 10-char key id      APNS_TEAM_ID  Apple team id
//   APNS_TOPIC     the app's bundle id (default org.stackerbot.app)
//   APNS_HOST      default api.push.apple.com (TestFlight + App Store); api.sandbox.push.apple.com for Xcode builds
import crypto from "node:crypto";
import { readFileSync } from "node:fs";
import http2 from "node:http2";

const b64 = (x) => Buffer.from(typeof x === "string" ? x : JSON.stringify(x)).toString("base64url");

export function makePusher(env = process.env) {
  const { APNS_KEY_FILE, APNS_KEY_ID, APNS_TEAM_ID } = env;
  if (!APNS_KEY_FILE || !APNS_KEY_ID || !APNS_TEAM_ID) return null;
  const key = crypto.createPrivateKey(readFileSync(APNS_KEY_FILE));
  const topic = env.APNS_TOPIC || "org.stackerbot.app";
  const host = `https://${env.APNS_HOST || "api.push.apple.com"}`;
  let jwt, jwtAt = 0, session;
  // Apple wants the token reissued between 20 and 60 minutes; 40 is safe both ways.
  const auth = () => {
    if (Date.now() - jwtAt > 40 * 60_000) {
      const head = `${b64({ alg: "ES256", kid: APNS_KEY_ID })}.${b64({ iss: APNS_TEAM_ID, iat: Math.floor(Date.now() / 1000) })}`;
      jwt = `${head}.${crypto.sign("sha256", Buffer.from(head), { key, dsaEncoding: "ieee-p1363" }).toString("base64url")}`;
      jwtAt = Date.now();
    }
    return jwt;
  };
  const connect = () => {
    if (session && !session.closed && !session.destroyed) return session;
    session = http2.connect(host);
    session.on("error", () => {}); // a dropped connection just reconnects on the next push
    session.unref();
    return session;
  };
  // Resolves to "ok", "gone" (the token is dead: forget it) or "fail". Never rejects.
  return (token, { title, body, data = {} }) => new Promise((resolve) => {
    try {
      const req = connect().request({ ":method": "POST", ":path": `/3/device/${token}`, authorization: `bearer ${auth()}`,
        "apns-topic": topic, "apns-push-type": "alert", "apns-priority": "10", "content-type": "application/json" });
      let out = "";
      req.setEncoding("utf8");
      req.on("response", (h) => (req.status = h[":status"]));
      req.on("data", (d) => (out += d));
      req.on("end", () => resolve(req.status === 200 ? "ok" : req.status === 410 || /BadDeviceToken|Unregistered/.test(out) ? "gone" : (console.warn("apns", req.status, out), "fail")));
      req.on("error", () => resolve("fail"));
      req.end(JSON.stringify({ aps: { alert: { title, body }, sound: "default" }, ...data }));
    } catch {
      resolve("fail");
    }
  });
}
